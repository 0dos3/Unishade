// Depth estimation as a Unishade add-on, Depth.dll. Depth Anything V2 runs through ONNX Runtime on DirectML
// (depth_model.cpp) on a Direct3D 12 device of its own. Direct3D 11 on the same graphics card takes the frame Unishade
// shares, makes the model's input from it and turns the model's output into DEPTH. The model runs on a worker thread
// and can take longer than a frame: frames that arrive meanwhile are skipped, and DEPTH keeps the last estimate.
//
// The files it needs are in its folder with it: depth-anything-v2-small.onnx, onnxruntime.dll and DirectML.dll.
//
// The model can also run on another graphics card, as depth_placement.h decides. Shrinking the frame and making DEPTH
// stay on Unishade's card, which holds the frame and DEPTH, so only the model's input and output cross, a few
// megabytes at most. They go through buffers in a heap both cards reach, which Direct3D 12 shares across adapters with
// D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, with a fence shared the same way. A copy queue on Unishade's card moves them
// between those buffers and the textures Direct3D 11 shares, so neither card waits for the processor.

#include "depth_fault.h"
#include "depth_job.h"
#include "depth_model.h"
#include "depth_placement.h"
#include "depth_shared.h"
#include "depth_stats.h"
#include <unishade_addon.h>

#include <d3d11_4.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <winrt/base.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;

using namespace depth;

constexpr wchar_t kModelFile[] = L"" DEPTH_MODEL_FILE;
// The model's input and output go between the Direct3D 11 and 12 devices in textures, since only textures can be
// shared between them, and DirectML takes buffers. The textures hold the values in order, in rows of this many bytes,
// so Direct3D 12 copies them to and from packed buffers. Rows this wide keep the largest input under 16384 of them.
constexpr UINT kRowBytes = 16 * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;

// Preprocess turns the frame into the model's input. Peak, Smooth and Upsample turn its output into DEPTH. They follow
// kShaderShared.
constexpr char kShaders[] = R"(
cbuffer Sizes : register(b0)
{
    uint2 SourceSize;
    uint2 ModelSize;  // of the model's input and output
    uint InputWidth;  // values in a row of the input texture
    uint OutputWidth; // and of the output texture
};
Texture2D<float4> Source : register(t0);
Texture2D<float> Result : register(t1);
StructuredBuffer<float4> Smoothed : register(t2);
Texture2D<float4> Guide : register(t3);
RWTexture2D<float> Input : register(u0);
RWByteAddressBuffer Keys : register(u1);
RWStructuredBuffer<float4> State : register(u2);
RWTexture2D<float> Depth : register(u3);
RWTexture2D<float4> GuideTarget : register(u4);

void Store(uint index, float value)
{
    Input[uint2(index % InputWidth, index / InputWidth)] = value;
}

float Load(uint index)
{
    return Result.Load(int3(index % OutputWidth, index / OutputWidth, 0));
}

// Box-filters the frame down to the model size and writes planar, ImageNet-normalized RGB, and the colors themselves
// for Upsample.
[numthreads(16, 16, 1)]
void Preprocess(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= ModelSize))
        return;
    uint2 begin = id.xy * SourceSize / ModelSize;
    uint2 end = max((id.xy + 1) * SourceSize / ModelSize, begin + 1);
    float3 sum = 0;
    for (uint y = begin.y; y < end.y; ++y)
        for (uint x = begin.x; x < end.x; ++x)
            sum += Source.Load(int3(x, y, 0)).rgb;
    float3 average = sum / ((end.x - begin.x) * (end.y - begin.y));
    GuideTarget[id.xy] = float4(average, 1);
    float3 color = (average - Mean) / Std;
    uint plane = ModelSize.x * ModelSize.y;
    uint index = id.y * ModelSize.x + id.x;
    Store(index, color.r);
    Store(index + plane, color.g);
    Store(index + 2 * plane, color.b);
}

// Floats as unsigned numbers in the same order, for atomics.
uint Ordered(float value)
{
    uint bits = asuint(value);
    return bits & 0x80000000 ? ~bits : bits | 0x80000000;
}

float Unordered(uint key)
{
    return asfloat(key & 0x80000000 ? key & 0x7FFFFFFF : ~key);
}

groupshared float Peaks[256];

// Finds the highest value of the output, the nearest point. Keys starts out zero, below every key.
[numthreads(256, 1, 1)]
void Peak(uint3 id : SV_DispatchThreadID, uint thread : SV_GroupIndex)
{
    Peaks[thread] = Load(min(id.x, ModelSize.x * ModelSize.y - 1));
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 128; step > 0; step >>= 1)
    {
        if (thread < step)
            Peaks[thread] = max(Peaks[thread], Peaks[thread + step]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread == 0)
    {
        uint previous;
        Keys.InterlockedMax(0, Ordered(Peaks[0]), previous);
    }
}

// Moves the peak kept in State towards the output's. State starts out zero, until z marks it as set.
[numthreads(1, 1, 1)]
void Smooth()
{
    float peak = Unordered(Keys.Load(0));
    float4 state = State[0];
    if (state.z == 0)
        state.x = peak;
    State[0] = float4(state.x + (peak - state.x) * PeakSmoothing, 0, 1, 0);
}

// Upsamples the output to the frame's size with a joint bilateral filter, as Weight says.
[numthreads(16, 16, 1)]
void Upsample(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= SourceSize))
        return;
    float3 color = Source.Load(int3(id.xy, 0)).rgb;
    float2 position = (id.xy + 0.5) * ModelSize / SourceSize - 0.5;
    int2 corner = int2(floor(position)) - 1;
    float sum = 0;
    float weights = 0;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            int2 texel = corner + int2(x, y);
            float2 offset = texel - position;
            texel = clamp(texel, 0, int2(ModelSize) - 1);
            float3 difference = Guide.Load(int3(texel, 0)).rgb - color;
            float weight = Weight(offset, difference);
            sum += weight * Load(texel.y * ModelSize.x + texel.x);
            weights += weight;
        }
    Depth[id.xy] = StoredDepth(sum / weights / max(Smoothed[0].x, 1e-6));
}
)";

constexpr const char* kEntryPoints[] = { "Preprocess", "Peak", "Smooth", "Upsample" };

// What Depth measures. The stages on a graphics card come from timestamps on that card's queue, read once the work is
// done, so measuring never waits. Each is the time between two timestamps on one queue, since queues and cards each
// have a clock of their own: how long work waited for another queue is not among them.
enum Figure : size_t
{
    kCopy,       // Direct3D 11 copying the frame
    kPreprocess, // and shrinking it into the model's input
    kPeak,       // finding the nearest point of the model's output
    kSmooth,
    kUpsample,   // making DEPTH
    kCopyIn,     // the model's card copying its input into its own memory
    kModel,
    kCopyOut,
    kSend,       // Unishade's copy queue putting the input where the other card reads it
    kReturn,     // and copying the other card's output back
    kSubmit,     // the worker handing a run over, on the processor
    kAwait,      // the worker waiting for the other card, on the processor
    kLatency,    // from the frame arriving to its depth becoming DEPTH
    kAge,        // how long ago DEPTH's picture was last shown when effects read it, 0 while it still is
    kFigures,
};

constexpr const char* kFigureNames[] = { "copying the frame", "shrinking it", "finding the nearest point", "smoothing that", "making DEPTH",
                                         "copying the input on the model's card", "the model", "copying the output on the model's card",
                                         "sending the input to the other card", "copying the output back", "handing a run over, on the processor",
                                         "waiting for the other card, on the processor", "from frame to DEPTH", "how far DEPTH trails the picture as effects read it" };
static_assert(std::size(kFigureNames) == kFigures);

std::vector<Series> MakeFigures()
{
    std::vector<Series> figures;
    for (size_t i = 0; i < kFigures; ++i)
        // Stages and copies take fractions of a millisecond, and the model, waits and ages up to seconds.
        figures.emplace_back(i < kSubmit && i != kModel ? 0.01 : 1.0, 4000);
    return figures;
}

// The points Direct3D 11 puts timestamps at in a frame: making DEPTH from the last result, then copying the frame and
// making the next input. A frame that does only one of them has only its points.
enum Point : size_t
{
    kPublishStart,
    kPeakEnd,
    kSmoothEnd,
    kUpsampleEnd,
    kCopyStart,
    kCopyEnd,
    kPreprocessEnd,
    kPoints,
};

// Timestamps of one frame, read a few frames later.
struct FrameTimer
{
    winrt::com_ptr<ID3D11Query> disjoint;
    std::array<winrt::com_ptr<ID3D11Query>, kPoints> stamps;
    unsigned used = 0;
    bool open = false;
    bool pending = false;
};

std::wstring Wide(const char* text)
{
    const int size = MultiByteToWideChar(CP_UTF8, 0, text, -1, nullptr, 0);
    std::wstring wide(size > 0 ? size - 1 : 0, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text, -1, wide.data(), size);
    return wide;
}

std::string Hex(HRESULT result)
{
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08X", static_cast<unsigned>(result));
    return text;
}

std::string Narrow(const std::wstring& text)
{
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string narrow(size > 0 ? size - 1 : 0, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, narrow.data(), size, nullptr, nullptr);
    return narrow;
}

// Thrown where the other card lacks something the model needs on it, so building the model there again could only fail
// the same way.
class Incompatible : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

// Waits up to timeout milliseconds for a fence to reach a value. False when it did not, or there was no event to wait
// with. A removed device's fence reads UINT64_MAX, which counts as reached here; callers that need to know whether work
// finished rather than stopped ask the device too.
bool WaitFor(ID3D12Fence* fence, uint64_t value, DWORD timeout)
{
    if (fence->GetCompletedValue() >= value)
        return true;
    const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event)
        return false;
    const bool reached = SUCCEEDED(fence->SetEventOnCompletion(value, event)) && WaitForSingleObject(event, timeout) == WAIT_OBJECT_0;
    CloseHandle(event);
    return reached;
}

void CreateLists(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, winrt::com_ptr<ID3D12CommandAllocator>& allocator,
                 winrt::com_ptr<ID3D12GraphicsCommandList>& list);

// The model and everything its runs use on the card it runs on, kept together so it is released together, and only once
// no graphics card still uses any of it.
struct Engine
{
    bool other = false;
    winrt::com_ptr<ID3D12Device> device;
    // The other card it was made on, which only identifies it, as one of Depth's adapterObjects.
    IDXGIAdapter1* adapter = nullptr;
    std::unique_ptr<DepthModel> model;
    int width = 0;
    int height = 0;
    unsigned boundVersion = 0;
    // On device: what the model reads and writes.
    winrt::com_ptr<ID3D12Resource> inputBuffer;
    winrt::com_ptr<ID3D12Resource> outputBuffer;
    // Timestamps on the model's queue: before and after copying the input in, after the model and after copying the
    // output out.
    winrt::com_ptr<ID3D12QueryHeap> timerHeap;
    winrt::com_ptr<ID3D12Resource> timerReadback;
    UINT64 timerFrequency = 0;

    // Only on the other card. list runs on the model's queue. toOther is signalled by Unishade's copy queue once an
    // input is in the heap, and fromOther by the model's queue once an output is; each is made on the card that signals
    // it and opened on the other, and has one queue that signals it, so its value only goes up.
    winrt::com_ptr<ID3D12CommandAllocator> allocator;
    winrt::com_ptr<ID3D12GraphicsCommandList> list;
    winrt::com_ptr<ID3D12Fence> toOther;
    winrt::com_ptr<ID3D12Fence> toOtherThere;
    winrt::com_ptr<ID3D12Fence> fromOther;
    winrt::com_ptr<ID3D12Fence> fromOtherHere;
    uint64_t sent = 0;
    uint64_t returned = 0;
    // The heap on Unishade's card the input and output cross in, and the same memory as the other card sees it.
    winrt::com_ptr<ID3D12Heap> heap;
    winrt::com_ptr<ID3D12Heap> heapThere;
    winrt::com_ptr<ID3D12Resource> crossInput;
    winrt::com_ptr<ID3D12Resource> crossOutput;
    winrt::com_ptr<ID3D12Resource> thereInput;
    winrt::com_ptr<ID3D12Resource> thereOutput;
    UINT64 inputBytes = 0;
    UINT64 outputBytes = 0;
    // Only when UNISHADE_DEPTH_FAULT holds the other card back: a fence on it that a run waits for, which the processor
    // signals once opensAt passes, as Depth::OpenGate says.
    winrt::com_ptr<ID3D12Fence> gate;
    uint64_t gateValue = 0;
    double opensAt = 0;

    // Set once it is retired: a fence the model's queue signals behind everything it was given, whether that fence could
    // be made, and the value of Unishade's copy queue's fence that the heap's last use there is done at.
    winrt::com_ptr<ID3D12Fence> idle;
    bool idleUnknown = false;
    winrt::com_ptr<ID3D12Fence> bridge;
    uint64_t bridgeValue = 0;

    bool Removed() const { return device && FAILED(device->GetDeviceRemovedReason()); }
    // No graphics card uses any of it any more: the queues that did finished, or the card was removed, after which
    // nothing runs there.
    bool Finished() const
    {
        const bool queue = Removed() || (!idleUnknown && (!idle || idle->GetCompletedValue() >= 1));
        const bool copies = !bridge || bridge->GetCompletedValue() >= bridgeValue;
        return queue && copies;
    }

    // Releases what is made on Unishade's card for the path between the cards, once its copy queue is done with it, or
    // that card was removed. The other card holds its own references to the shared heap and fences, so whatever it still
    // runs keeps them. Nothing else on Unishade's card then holds its device, which has to be released entirely before
    // a new one can be made after it was removed, even while the other card still has work.
    void ReleaseUnishadeSide()
    {
        if (!other || (bridge && bridge->GetCompletedValue() < bridgeValue))
            return;
        crossInput = nullptr;
        crossOutput = nullptr;
        heap = nullptr;
        toOther = nullptr;
        fromOtherHere = nullptr;
        bridge = nullptr;
    }
};

class Depth
{
public:
    explicit Depth(const UnishadeHost& host);
    ~Depth();
    void Frame(const UnishadeFrame& frame);
    void Ui(const UnishadeUi& ui);

private:
    void Log(UnishadeLogLevel level, const char* format, ...);
    void ListAdapters(IDXGIFactory4* factory, const LUID& unishade);
    std::wstring PickedFile() const;
    void ChooseOther(OtherKind kind);
    double Seconds() const;
    void CreateD3D12();
    void ReleaseD3D12();
    bool D3D12Removed() const;
    void CreateBridge();
    void PrepareBridge();
    std::unique_ptr<Engine> CreateOtherEngine();
    void CreateCrossBuffers(Engine& engine, UINT64 inputSize, UINT64 outputSize);
    void CreateTimer(Engine& engine);
    void CreateBridgeTimer();
    void RecordRunTimes();
    void Act(Fault fault, unsigned count, const char* what);
    void RemoveDevice(ID3D12Device* removed);
    void OpenGate(Engine& engine);
    void Retire(std::unique_ptr<Engine> old);
    void DrainRetired();
    void SetStage(JobState stage);
    void RunHere(Engine& engine, ID3D12Resource* inputTexture, ID3D12Resource* outputTexture);
    bool RunOnOther(Engine& engine, ID3D12Resource* inputTexture, ID3D12Resource* outputTexture);
    bool AwaitOther(Engine& engine);
    void Stop();
    void Worker();
    void Request(uint64_t value);
    void Dispatch(size_t shader, std::array<ID3D11ShaderResourceView*, 4> views, std::array<ID3D11UnorderedAccessView*, 5> targets, UINT x, UINT y);
    void Open(const UnishadeFrame& frame);
    void Update(ID3D11Texture2D* source, uint64_t picture, int size, GpuChoice choice, double limitMs);
    void WatchStall();
    void AbandonOther(const std::string& reason, bool permanent);
    void Resize(const D3D11_TEXTURE2D_DESC& frame, int size);
    void CreateSharedTexture(size_t count, bool half, UINT bind, winrt::com_ptr<ID3D11Texture2D>& texture, HANDLE& handle);
    void CreateShared();
    void ReleaseShared();
    void Publish();
    void LogState();
    const char* ModelCard() const;
    void Record(Figure figure, double value);
    void CreateFrameTimers();
    void Stamp(Point point);
    void EndFrameTimer();
    void CollectFrameTimers(bool wait);
    void LogFigures();
    void LogInterval();

    const UnishadeHost& host;
    std::wstring directory;
    const Clock::time_point startedAt = Clock::now();
    winrt::com_ptr<IDXGIAdapter1> adapter;

    // Every graphics card the system lists, and the one the model moves to, which is empty without one. Read once at
    // the start: a card that goes away makes the other device fail, which brings the model back.
    std::vector<Adapter> adapters;
    std::vector<winrt::com_ptr<IDXGIAdapter1>> adapterObjects;
    winrt::com_ptr<IDXGIAdapter1> otherAdapter;
    std::string otherName;
    std::string otherUnavailable;
    Placement placement;
    // How the other card is picked, and the card picked under Depth's settings, by AdapterId. A test's card set by the
    // environment is kept whatever the setting says.
    OtherKind otherKind = OtherKind::Automatic;
    OtherKind wantedKind = OtherKind::Automatic;
    std::string picked;
    bool pickedChanged = false;
    bool chosen = false;
    bool testedOther = false;

    // Direct3D 11, which Unishade's frames and DEPTH are opened on. Only the main thread uses it.
    winrt::com_ptr<ID3D11Device5> device;
    winrt::com_ptr<ID3D11DeviceContext4> context;
    std::array<winrt::com_ptr<ID3D11ComputeShader>, std::size(kEntryPoints)> shaders;
    winrt::com_ptr<ID3D11Buffer> sizes;
    // Unishade's, for the frame's generation.
    uint64_t generation = UINT64_MAX;
    winrt::com_ptr<ID3D11Fence> hostFence;
    winrt::com_ptr<ID3D11Texture2D> color;
    winrt::com_ptr<ID3D11Texture2D> depth;
    winrt::com_ptr<ID3D11UnorderedAccessView> depthTarget;

    int width = 0; // model input and output size, follows the frame's aspect ratio
    int height = 0;
    int size = 0;  // their longest side, as Detail picks it
    UINT sourceWidth = 0;
    UINT sourceHeight = 0;
    std::optional<uint64_t> lastInput;
    Clock::time_point requestedAt{};
    std::atomic<double> workerMs = 0;
    bool slowRequestLogged = false;
    winrt::com_ptr<ID3D11Texture2D> frameCopy;
    winrt::com_ptr<ID3D11ShaderResourceView> frameView;
    // What the estimate in flight was made from.
    JobKey job;

    // Made for each frame and model size. The input and output textures are shared with the Direct3D 12 device, like
    // the fence.
    winrt::com_ptr<ID3D11Texture2D> input;
    winrt::com_ptr<ID3D11UnorderedAccessView> inputTarget;
    winrt::com_ptr<ID3D11Texture2D> guide;
    winrt::com_ptr<ID3D11UnorderedAccessView> guideTarget;
    winrt::com_ptr<ID3D11ShaderResourceView> guideView;
    winrt::com_ptr<ID3D11Texture2D> output;
    winrt::com_ptr<ID3D11ShaderResourceView> outputView;
    winrt::com_ptr<ID3D11Buffer> keys;
    winrt::com_ptr<ID3D11UnorderedAccessView> keysTarget;
    winrt::com_ptr<ID3D11Buffer> state;
    winrt::com_ptr<ID3D11UnorderedAccessView> stateTarget;
    winrt::com_ptr<ID3D11ShaderResourceView> stateView;
    winrt::com_ptr<ID3D11Fence> fence;
    // The fence value the last output is ready at. Each run takes the next two, with its input ready at the first.
    uint64_t fenceValue = 0;

    winrt::com_ptr<ID3D12Device> d3d12;
    winrt::com_ptr<ID3D12Fence> d3d12Fence;
    HANDLE fenceHandle = nullptr;
    winrt::com_ptr<ID3D12CommandAllocator> allocator;
    winrt::com_ptr<ID3D12GraphicsCommandList> list;

    // The copy queue on Unishade's card that moves the model's input and output to and from the other card's heap. It
    // only ever waits for Direct3D 11's input and for results the worker already saw finish, never for the other card,
    // so a card that hangs cannot hold it. bridgeFence follows everything it was given.
    winrt::com_ptr<ID3D12CommandQueue> bridgeQueue;
    winrt::com_ptr<ID3D12CommandAllocator> bridgeAllocator;
    winrt::com_ptr<ID3D12GraphicsCommandList> bridgeList;
    winrt::com_ptr<ID3D12Fence> bridgeFence;
    uint64_t bridgeValue = 0;
    HANDLE otherEvent = nullptr;
    // Timestamps around the copy queue's two copies, where copy queues can take them: before and after sending the
    // input, before and after copying the output back.
    winrt::com_ptr<ID3D12QueryHeap> bridgeTimerHeap;
    winrt::com_ptr<ID3D12Resource> bridgeTimerReadback;
    UINT64 bridgeTimerFrequency = 0;

    // The worker owns the engines, the Direct3D 12 side and the fields below. While busy is set it reads them and writes
    // the model's size and types, and the main thread only touches them while it is clear.
    std::unique_ptr<Engine> engine;
    std::unique_ptr<Engine> loading;
    // Engines a graphics card may still use, kept until it is done. The other card is not used again while one of its
    // engines is here, so there is one of those at most.
    std::vector<std::unique_ptr<Engine>> retired;
    std::atomic<bool> otherRetired = false;
    std::thread worker;
    HANDLE request = nullptr;
    std::atomic<bool> stopping = false;
    std::atomic<bool> busy = false;
    std::atomic<bool> done = false;
    std::atomic<bool> failed = false;
    std::string failure;
    // Whether the model is to run on the other card, which the worker builds it for along with its size, and whether
    // it does. A failure there is not the add-on's: the model comes back to Unishade's card.
    bool requestOther = false;
    std::atomic<bool> runsOnOther = false;
    std::atomic<bool> otherFailed = false;
    bool otherPermanent = false;
    std::string otherFailure;
    // Where the worker is with the estimate in flight, since when, and whether the main thread gave up on it.
    std::atomic<JobState> stage = JobState::Idle;
    std::atomic<double> stageSince = 0;
    std::atomic<bool> cancel = false;
    double cancelledAt = 0;
    bool unresponsive = false;
    // The fence value the input is ready at, or 0 to only build the model for width and height.
    uint64_t inputValue = 0;
    // The last value the worker had Unishade's card signal on d3d12Fence for a finished output.
    uint64_t outputQueued = 0;
    // Goes up whenever the shared textures are made again, with their handles.
    unsigned version = 0;
    HANDLE inputHandle = nullptr;
    HANDLE outputHandle = nullptr;
    int modelWidth = 0;
    int modelHeight = 0;
    bool halfInput = false;
    bool halfOutput = false;
    // The types the shared textures were made for, which a model built again has to match.
    bool sharedHalfInput = false;
    bool sharedHalfOutput = false;

    // The failure UNISHADE_DEPTH_FAULT asks the worker to act out, and its counts of model loads and runs it strikes at.
    std::vector<FaultPlan> faults;
    // Whether Depth times its stages, which UNISHADE_DEPTH_TIMING=0 turns off.
    bool timing = true;
    unsigned loads = 0;
    unsigned runs = 0;

    // The worker's times for the run in flight, read once it is done.
    std::atomic<double> awaitMs = 0;

    // What Depth measures, for the log line every half minute and for since it started. Only the main thread uses them.
    Clock::time_point statisticsSince = Clock::now();
    // The card the results in interval came from, so a line never puts one card's results under another's name.
    std::string intervalCard;
    std::vector<Series> interval = MakeFigures();
    std::vector<Series> total = MakeFigures();
    std::array<FrameTimer, 6> frameTimers;
    size_t frameTimer = 0;
    bool timed = false;
    unsigned long long timersMissed = 0;

    // For the controls: averages since the model last moved, and counts since the add-on started.
    double latencyAverage = 0;
    double modelAverage = 0;
    unsigned latencyCount = 0;
    unsigned modelCount = 0;
    double publishedAt = -1;   // when the last result became DEPTH
    double publishedFrom = -1; // when the frame it came from arrived
    uint64_t publishedPicture = 0;
    double publishedShownAt = 0; // when DEPTH's picture was last shown
    double jobShownAt = 0;       // and the estimate in flight's
    double rateSince = 0;
    unsigned rateCount = 0;
    double updateRate = 0;
    unsigned long long discarded = 0;
    unsigned long long skipped = 0;
    unsigned long long otherFailures = 0;
    std::string lastFailure;
    std::optional<uint64_t> lastSeen;
};

void Depth::Log(UnishadeLogLevel level, const char* format, ...)
{
    char text[1024];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    host.log(&host, level, text);
}

Depth::Depth(const UnishadeHost& unishade) : host(unishade), directory(Wide(unishade.folder))
{
    if (GetFileAttributesW((directory + kModelFile).c_str()) == INVALID_FILE_ATTRIBUTES)
        throw std::runtime_error("The model is missing: " + Narrow(directory + kModelFile) + ".");
    winrt::com_ptr<IDXGIFactory4> factory;
    winrt::check_hresult(CreateDXGIFactory1(IID_PPV_ARGS(factory.put())));
    LUID luid;
    std::memcpy(&luid, host.adapter, sizeof(luid));
    if (FAILED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(adapter.put()))))
        throw std::runtime_error("Direct3D does not know the graphics card Unishade draws with.");
    ListAdapters(factory.get(), luid);
    if (FILE* file = nullptr; _wfopen_s(&file, PickedFile().c_str(), L"r") == 0 && file)
    {
        char line[64] = "";
        if (std::fgets(line, sizeof(line), file))
            picked.assign(line, std::strcspn(line, "\r\n"));
        std::fclose(file);
    }

    winrt::com_ptr<ID3D11Device> created;
    winrt::com_ptr<ID3D11DeviceContext> createdContext;
    winrt::check_hresult(D3D11CreateDevice(adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, created.put(), nullptr,
                                           createdContext.put()));
    device = created.as<ID3D11Device5>();
    context = createdContext.as<ID3D11DeviceContext4>();
    const std::string source = std::string("#define CONSTANT static const\n") + kShaderShared + kShaders;
    for (size_t i = 0; i < std::size(kEntryPoints); ++i)
    {
        winrt::com_ptr<ID3DBlob> code, errors;
        if (FAILED(D3DCompile(source.data(), source.size(), "depth", nullptr, nullptr, kEntryPoints[i], "cs_5_0", 0, 0, code.put(), errors.put())))
            throw std::runtime_error(errors ? static_cast<const char*>(errors->GetBufferPointer()) : "Compute shaders are unavailable on this graphics card.");
        winrt::check_hresult(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, shaders[i].put()));
    }
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = 32;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    winrt::check_hresult(device->CreateBuffer(&desc, nullptr, sizes.put()));
    // For depth_check, which compares Depth with and without measuring its stages.
    char off[2] = "";
    timing = !(GetEnvironmentVariableA("UNISHADE_DEPTH_TIMING", off, sizeof(off)) == 1 && off[0] == '0');
    if (!timing)
        Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_TIMING is 0, so Depth does not time its stages.");
    CreateFrameTimers();

    // For depth_check, which runs the paths a failing card takes on cards that work, as depth_fault.h says.
    char plan[256] = "";
    const DWORD length = GetEnvironmentVariableA("UNISHADE_DEPTH_FAULT", plan, sizeof(plan));
    if (length > 0 && length < sizeof(plan))
    {
        if (ParseFaults(plan, faults))
            Log(UNISHADE_LOG_WARNING, "UNISHADE_DEPTH_FAULT is set, so Depth acts out the failure %s, for testing.", plan);
        else
            Log(UNISHADE_LOG_WARNING, "UNISHADE_DEPTH_FAULT holds %s, which is no failure Depth can act out, so it is ignored.", plan);
    }

    request = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    otherEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!request || !otherEvent)
        throw std::runtime_error("Windows could not make the events the add-on waits with.");
    worker = std::thread(&Depth::Worker, this);
    Log(UNISHADE_LOG_INFO, "Started with %ls%ls.", directory.c_str(), kModelFile);
}

// Waits for the worker, which finishes with the graphics cards before it returns. A worker stuck inside a graphics driver
// holds this up too: there is no safe way to leave a thread that is inside one.
Depth::~Depth()
{
    if (worker.joinable())
    {
        stopping = true;
        cancel = true;
        SetEvent(request);
        worker.join();
    }
    CollectFrameTimers(true);
    LogFigures();
    ReleaseD3D12();
    for (HANDLE handle : { inputHandle, outputHandle, request, otherEvent })
        if (handle)
            CloseHandle(handle);
}

// Lists the graphics cards and what each is. A card can run the model when Direct3D 12 can make a device on it; the
// device made here only asks whether the card shares memory with the processor, as one built into it does, and goes
// again at once. Whether DirectML and sharing across cards work there shows only when the model is built on it, and a
// card that lacks them is not tried again. ChooseOther then picks the card the model moves to.
void Depth::ListAdapters(IDXGIFactory4* factory, const LUID& unishade)
{
    for (UINT i = 0;; ++i)
    {
        winrt::com_ptr<IDXGIAdapter1> candidate;
        if (factory->EnumAdapters1(i, candidate.put()) == DXGI_ERROR_NOT_FOUND)
            break;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(candidate->GetDesc1(&desc)))
            continue;
        Adapter listed;
        listed.name = Narrow(desc.Description);
        listed.vendorId = desc.VendorId;
        listed.deviceId = desc.DeviceId;
        listed.subsystemId = desc.SubSysId;
        listed.dedicatedMemory = desc.DedicatedVideoMemory;
        listed.sharedMemory = desc.SharedSystemMemory;
        listed.unishade = desc.AdapterLuid.LowPart == unishade.LowPart && desc.AdapterLuid.HighPart == unishade.HighPart;
        listed.software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        bool coherent = false;
        if (winrt::com_ptr<ID3D12Device> probe;
            !listed.software && SUCCEEDED(D3D12CreateDevice(candidate.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(probe.put()))))
        {
            listed.usable = true;
            D3D12_FEATURE_DATA_ARCHITECTURE1 architecture{};
            if (SUCCEEDED(probe->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &architecture, sizeof(architecture))))
            {
                listed.integrated = architecture.UMA;
                coherent = architecture.CacheCoherentUMA;
            }
        }
        Log(UNISHADE_LOG_INFO, "Graphics card: %s, %s, LUID %08lX:%08lX, %llu MB of its own and %llu MB shared%s%s%s%s.", listed.name.c_str(),
            AdapterId(listed).c_str(), static_cast<unsigned long>(desc.AdapterLuid.HighPart), desc.AdapterLuid.LowPart,
            static_cast<unsigned long long>(listed.dedicatedMemory >> 20), static_cast<unsigned long long>(listed.sharedMemory >> 20),
            listed.unishade ? ", Unishade draws with it" : "", listed.software ? ", software" : "", !listed.usable && !listed.software ? ", no Direct3D 12" : "",
            !listed.usable    ? ""
            : coherent        ? ", built into the processor, with memory coherent with it"
            : listed.integrated ? ", built into the processor"
                              : ", dedicated");
        adapters.push_back(listed);
        adapterObjects.push_back(candidate);
    }
    const int other = PickOther(adapters, OtherKind::Automatic, "", otherUnavailable);
    // For depth_check on a computer with one graphics card: the same card stands in for the other one. Direct3D 12 makes
    // one device per card, so this runs every copy, fence and heap of the path between two cards, though not its speed,
    // and it cannot show what a second card's own driver does.
    // For depth_check too: UNISHADE_DEPTH_OTHER=software takes the processor's Direct3D 12 adapter, WARP, for the other
    // card. It is a device apart from Unishade's card's, so removing one leaves the other working, as with two cards, and
    // it shares memory and fences with a graphics card. It only tests that path and its failures: it takes seconds for
    // an estimate, and DirectML's model on it returns zeros, so its depth stays at the far plane.
    char software[9] = "";
    if (GetEnvironmentVariableA("UNISHADE_DEPTH_OTHER", software, sizeof(software)) == 8 && std::strcmp(software, "software") == 0)
        for (size_t i = 0; i < adapters.size(); ++i)
            if (adapters[i].software && SUCCEEDED(D3D12CreateDevice(adapterObjects[i].get(), D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), nullptr)))
            {
                otherAdapter = adapterObjects[i];
                otherName = adapters[i].name + " (software, for testing)";
                otherUnavailable.clear();
                testedOther = true;
                Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_OTHER is software, so the model's other card is %s.", adapters[i].name.c_str());
                return;
            }
    char same[2] = "";
    if (other < 0 && GetEnvironmentVariableA("UNISHADE_DEPTH_SAME_CARD", same, sizeof(same)) == 1 && same[0] == '1')
    {
        otherAdapter = adapter;
        otherName = "Unishade's graphics card as the other one";
        otherUnavailable.clear();
        testedOther = true;
        Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_SAME_CARD is set, so the model's other card is Unishade's, as a simulation.");
    }
}

// The file a card picked under Depth's settings is kept in, in Unishade's data folder: Unishade keeps only the settings
// add-ons list, and a card can only be picked from the cards this computer has.
std::wstring Depth::PickedFile() const
{
    return Wide(host.dataFolder ? host.dataFolder : "") + L"Depth graphics card.txt";
}

// Picks the card the model moves to, as the Other graphics card setting says. Only between runs: an engine on another
// card than the one picked goes the next time the worker is asked for the model. A new card starts with no failures
// and no measurements, since the old card's said nothing about it.
void Depth::ChooseOther(OtherKind kind)
{
    // The worker reads the other card and its name while it is busy, so a new pick waits for a later frame.
    if (testedOther || busy || (kind == otherKind && pickedChanged == false && chosen))
        return;
    const bool first = !chosen;
    otherKind = kind;
    pickedChanged = false;
    chosen = true;
    std::string reason;
    const int index = PickOther(adapters, kind, picked, reason);
    winrt::com_ptr<IDXGIAdapter1> next = index >= 0 ? adapterObjects[index] : nullptr;
    const bool changed = next != otherAdapter;
    // The log says what was picked the first time and whenever that changes, which is what reports of problems need.
    if (!first && !changed && reason == otherUnavailable)
        return;
    otherUnavailable = reason;
    if (index >= 0)
        Log(UNISHADE_LOG_INFO, "The other graphics card is %s.", adapters[index].name.c_str());
    else
        Log(UNISHADE_LOG_INFO, "There is no other graphics card for the model: %s", reason.c_str());
    if (!changed)
        return;
    otherAdapter = next;
    otherName = index >= 0 ? adapters[index].name : std::string();
    placement = Placement();
    if (requestOther)
    {
        modelWidth = modelHeight = 0;
        lastInput.reset();
    }
}

double Depth::Seconds() const
{
    return std::chrono::duration<double>(Clock::now() - startedAt).count();
}

const char* Depth::ModelCard() const
{
    return runsOnOther ? otherName.c_str() : "Unishade's graphics card";
}

// Makes the device the model runs on, the fence shared with the Direct3D 11 device, and what copies the model's input
// and output. Runs on the worker thread.
void Depth::CreateD3D12()
{
    if (FAILED(D3D12CreateDevice(adapter.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(d3d12.put()))))
        throw std::runtime_error("DirectX 12 is unavailable on this graphics card.");
    winrt::check_hresult(d3d12->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(d3d12Fence.put())));
    winrt::check_hresult(d3d12->CreateSharedHandle(d3d12Fence.get(), nullptr, GENERIC_ALL, nullptr, &fenceHandle));
    CreateLists(d3d12.get(), D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, list);
    outputQueued = 0;
}

// Releases what CreateD3D12 and CreateBridge made. The engines go first, by Retire. A copy queue that is still busy on
// a card that is not removed keeps what it uses, since releasing it under the queue would let the card write freed
// memory.
void Depth::ReleaseD3D12()
{
    if (bridgeFence && !WaitFor(bridgeFence.get(), bridgeValue, 1000) && !D3D12Removed())
    {
        Log(UNISHADE_LOG_WARNING, "Unishade's graphics card did not finish copying for the model, so what it copies with is left to the system.");
        static_cast<void>(bridgeQueue.detach());
        static_cast<void>(bridgeAllocator.detach());
        static_cast<void>(bridgeList.detach());
        static_cast<void>(bridgeFence.detach());
        // The queue may still write its timestamps.
        static_cast<void>(bridgeTimerHeap.detach());
        static_cast<void>(bridgeTimerReadback.detach());
    }
    bridgeList = nullptr;
    bridgeAllocator = nullptr;
    bridgeQueue = nullptr;
    bridgeFence = nullptr;
    bridgeValue = 0;
    bridgeTimerHeap = nullptr;
    bridgeTimerReadback = nullptr;
    bridgeTimerFrequency = 0;
    list = nullptr;
    allocator = nullptr;
    d3d12Fence = nullptr;
    if (fenceHandle)
        CloseHandle(std::exchange(fenceHandle, nullptr));
    d3d12 = nullptr;
}

// True once a GPU reset or driver update removed the model's device. Call from the worker, or from the main thread
// while the worker is idle.
bool Depth::D3D12Removed() const
{
    return d3d12 && FAILED(d3d12->GetDeviceRemovedReason());
}

D3D12_RESOURCE_DESC BufferDesc(UINT64 bytes, D3D12_RESOURCE_FLAGS flags)
{
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc = { 1, 0 };
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    return desc;
}

winrt::com_ptr<ID3D12Resource> CreateD3D12Buffer(ID3D12Device* device, UINT64 bytes)
{
    const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
    const D3D12_RESOURCE_DESC desc = BufferDesc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    winrt::com_ptr<ID3D12Resource> buffer;
    winrt::check_hresult(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(buffer.put())));
    return buffer;
}

void CreateLists(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, winrt::com_ptr<ID3D12CommandAllocator>& allocator,
                 winrt::com_ptr<ID3D12GraphicsCommandList>& list)
{
    winrt::check_hresult(device->CreateCommandAllocator(type, IID_PPV_ARGS(allocator.put())));
    winrt::check_hresult(device->CreateCommandList(0, type, allocator.get(), nullptr, IID_PPV_ARGS(list.put())));
    winrt::check_hresult(list->Close());
}

void Execute(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list)
{
    winrt::check_hresult(list->Close());
    ID3D12CommandList* lists[] = { list };
    queue->ExecuteCommandLists(1, lists);
}

// Records a copy of the values of a shared texture into a buffer, packed, or back.
void RecordCopy(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, ID3D12Resource* buffer, bool toBuffer)
{
    const D3D12_RESOURCE_DESC desc = texture->GetDesc();
    D3D12_TEXTURE_COPY_LOCATION textureLocation{ texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
    textureLocation.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION bufferLocation{ buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
    bufferLocation.PlacedFootprint = { 0, { desc.Format, static_cast<UINT>(desc.Width), desc.Height, 1, kRowBytes } };
    if (toBuffer)
        list->CopyTextureRegion(&bufferLocation, 0, 0, 0, &textureLocation, nullptr);
    else
    {
        list->CopyTextureRegion(&textureLocation, 0, 0, 0, &bufferLocation, nullptr);
        // Direct3D 11 reads it next, which needs it back in the common state. Read-only states return there on their own.
        D3D12_RESOURCE_BARRIER barrier{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
        barrier.Transition = { texture, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON };
        list->ResourceBarrier(1, &barrier);
    }
}

// Shares a fence made on one device with another, for the other card. Throws Incompatible where they cannot share it.
winrt::com_ptr<ID3D12Fence> ShareFence(ID3D12Device* from, ID3D12Fence* fence, ID3D12Device* to, const std::string& failure)
{
    HANDLE handle = nullptr;
    if (FAILED(from->CreateSharedHandle(fence, nullptr, GENERIC_ALL, nullptr, &handle)))
        throw Incompatible(failure);
    winrt::com_ptr<ID3D12Fence> opened;
    const HRESULT result = to->OpenSharedHandle(handle, IID_PPV_ARGS(opened.put()));
    CloseHandle(handle);
    if (FAILED(result))
        throw Incompatible(failure + " (" + Hex(result) + ")");
    return opened;
}

// Unishade's copy queue for the other card, made with the first engine there and kept with the Direct3D 12 device.
void Depth::CreateBridge()
{
    const D3D12_COMMAND_QUEUE_DESC copy{ D3D12_COMMAND_LIST_TYPE_COPY };
    winrt::check_hresult(d3d12->CreateCommandQueue(&copy, IID_PPV_ARGS(bridgeQueue.put())));
    CreateLists(d3d12.get(), D3D12_COMMAND_LIST_TYPE_COPY, bridgeAllocator, bridgeList);
    winrt::check_hresult(d3d12->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(bridgeFence.put())));
    bridgeValue = 0;
    CreateBridgeTimer();
}

// Timestamps on the copy queue, which only some cards take. Timing is only for the log and the controls, so copies run
// without it.
void Depth::CreateBridgeTimer()
{
    bridgeTimerHeap = nullptr;
    bridgeTimerReadback = nullptr;
    bridgeTimerFrequency = 0;
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 options{};
    if (!timing || FAILED(d3d12->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &options, sizeof(options))) || !options.CopyQueueTimestampQueriesSupported)
        return;
    D3D12_QUERY_HEAP_DESC queries{};
    queries.Type = D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP;
    queries.Count = 4;
    const D3D12_HEAP_PROPERTIES readback{ D3D12_HEAP_TYPE_READBACK };
    const D3D12_RESOURCE_DESC desc = BufferDesc(4 * sizeof(UINT64), D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(bridgeQueue->GetTimestampFrequency(&bridgeTimerFrequency)) ||
        FAILED(d3d12->CreateQueryHeap(&queries, IID_PPV_ARGS(bridgeTimerHeap.put()))) ||
        FAILED(d3d12->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                              IID_PPV_ARGS(bridgeTimerReadback.put()))))
    {
        bridgeTimerHeap = nullptr;
        bridgeTimerReadback = nullptr;
        bridgeTimerFrequency = 0;
    }
}

// Readies the copy queue's list for new commands. Its allocator can only be reset once the queue finished what it was
// given, which takes a copy's time; a queue that does not finish in a second is a card in trouble.
void Depth::PrepareBridge()
{
    if (!WaitFor(bridgeFence.get(), bridgeValue, 1000))
        throw std::runtime_error("Unishade's graphics card did not finish copying for the model.");
    winrt::check_hresult(bridgeAllocator->Reset());
    winrt::check_hresult(bridgeList->Reset(bridgeAllocator.get(), nullptr));
}

// Makes the other card's device and what links it to Unishade's: a fence in each direction, each made on the card that
// signals it. Runs on the worker thread.
std::unique_ptr<Engine> Depth::CreateOtherEngine()
{
    if (!otherAdapter)
        throw Incompatible("There is no other graphics card.");
    auto made = std::make_unique<Engine>();
    made->other = true;
    made->adapter = otherAdapter.get();
    Act(Fault::OtherDevice, loads, "DirectX 12 is unavailable on the other graphics card.");
    if (FAILED(D3D12CreateDevice(otherAdapter.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(made->device.put()))))
        throw Incompatible("DirectX 12 is unavailable on " + otherName + ".");
    CreateLists(made->device.get(), D3D12_COMMAND_LIST_TYPE_DIRECT, made->allocator, made->list);
    if (!bridgeQueue)
        CreateBridge();
    if (Plans(faults, Fault::OtherLate) || Plans(faults, Fault::OtherHang))
        winrt::check_hresult(made->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(made->gate.put())));
    Act(Fault::OtherFence, loads, "Unishade's graphics card cannot share a fence with another one.");
    constexpr D3D12_FENCE_FLAGS shared = D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER;
    if (FAILED(d3d12->CreateFence(0, shared, IID_PPV_ARGS(made->toOther.put()))))
        throw Incompatible("Unishade's graphics card cannot share a fence with another one.");
    made->toOtherThere = ShareFence(d3d12.get(), made->toOther.get(), made->device.get(), otherName + " cannot open a fence of Unishade's graphics card");
    if (FAILED(made->device->CreateFence(0, shared, IID_PPV_ARGS(made->fromOther.put()))))
        throw Incompatible(otherName + " cannot share a fence with another graphics card.");
    made->fromOtherHere = ShareFence(made->device.get(), made->fromOther.get(), d3d12.get(), "Unishade's graphics card cannot open a fence of " + otherName);
    return made;
}

// The buffers the model's input and output cross in, one heap on Unishade's card that the other card opens. Buffers
// rather than textures, since every Direct3D 12 card shares buffers across adapters and only some share textures. The
// heap's size and the buffers' places come from both devices, which can align them differently.
void Depth::CreateCrossBuffers(Engine& made, UINT64 inputSize, UINT64 outputSize)
{
    made.crossInput = made.crossOutput = made.thereInput = made.thereOutput = nullptr;
    made.heap = made.heapThere = nullptr;
    const D3D12_RESOURCE_DESC inputDesc = BufferDesc(inputSize, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
    const D3D12_RESOURCE_DESC outputDesc = BufferDesc(outputSize, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
    UINT64 align = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, inputSpace = 0, outputSpace = 0;
    for (ID3D12Device* each : { d3d12.get(), made.device.get() })
    {
        const D3D12_RESOURCE_ALLOCATION_INFO in = each->GetResourceAllocationInfo(0, 1, &inputDesc);
        const D3D12_RESOURCE_ALLOCATION_INFO out = each->GetResourceAllocationInfo(0, 1, &outputDesc);
        if (in.SizeInBytes == UINT64_MAX || out.SizeInBytes == UINT64_MAX)
            throw Incompatible("A graphics card cannot place buffers shared across cards.");
        align = std::max({ align, in.Alignment, out.Alignment });
        inputSpace = std::max(inputSpace, in.SizeInBytes);
        outputSpace = std::max(outputSpace, out.SizeInBytes);
    }
    const UINT64 outputOffset = (inputSpace + align - 1) / align * align;
    D3D12_HEAP_DESC heap{};
    heap.SizeInBytes = outputOffset + (outputSpace + align - 1) / align * align;
    heap.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.Alignment = align;
    // D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS would fit, but drivers refuse it with E_INVALIDARG on a heap shared across
    // adapters, as an NVIDIA GTX 1660 SUPER did.
    heap.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER;
    Act(Fault::OtherMemory, loads, "Unishade's graphics card cannot share memory with another one.");
    if (const HRESULT created = d3d12->CreateHeap(&heap, IID_PPV_ARGS(made.heap.put())); FAILED(created))
        throw Incompatible("Unishade's graphics card cannot share memory with another one (" + Hex(created) + ").");
    HANDLE handle = nullptr;
    winrt::check_hresult(d3d12->CreateSharedHandle(made.heap.get(), nullptr, GENERIC_ALL, nullptr, &handle));
    const HRESULT opened = made.device->OpenSharedHandle(handle, IID_PPV_ARGS(made.heapThere.put()));
    CloseHandle(handle);
    if (FAILED(opened))
        throw Incompatible(otherName + " cannot open memory shared by Unishade's graphics card (" + Hex(opened) + ").");
    winrt::check_hresult(d3d12->CreatePlacedResource(made.heap.get(), 0, &inputDesc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(made.crossInput.put())));
    winrt::check_hresult(
        d3d12->CreatePlacedResource(made.heap.get(), outputOffset, &outputDesc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(made.crossOutput.put())));
    winrt::check_hresult(
        made.device->CreatePlacedResource(made.heapThere.get(), 0, &inputDesc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(made.thereInput.put())));
    winrt::check_hresult(made.device->CreatePlacedResource(made.heapThere.get(), outputOffset, &outputDesc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                           IID_PPV_ARGS(made.thereOutput.put())));
    made.inputBytes = inputSize;
    made.outputBytes = outputSize;
}

// Timestamps on the queue the model runs on, around copying its input in, the model and copying its output out.
void Depth::CreateTimer(Engine& made)
{
    if (!timing)
        return;
    D3D12_QUERY_HEAP_DESC queries{};
    queries.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    queries.Count = 4;
    const D3D12_HEAP_PROPERTIES readback{ D3D12_HEAP_TYPE_READBACK };
    const D3D12_RESOURCE_DESC desc = BufferDesc(4 * sizeof(UINT64), D3D12_RESOURCE_FLAG_NONE);
    // Timing is only for the controls and the log, so depth runs without it.
    if (FAILED(made.model->Queue()->GetTimestampFrequency(&made.timerFrequency)) ||
        FAILED(made.device->CreateQueryHeap(&queries, IID_PPV_ARGS(made.timerHeap.put()))) ||
        FAILED(made.device->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                    IID_PPV_ARGS(made.timerReadback.put()))))
    {
        made.timerHeap = nullptr;
        made.timerReadback = nullptr;
        made.timerFrequency = 0;
    }
}

// Reads four timestamps a queue resolved into a readback buffer, and the milliseconds between each and the next. A
// time that is not known, such as on a queue that wrapped its clock, is negative.
std::array<double, 3> ReadTimes(ID3D12Resource* readback, UINT64 frequency)
{
    std::array<double, 3> times{ -1, -1, -1 };
    void* data = nullptr;
    const D3D12_RANGE range{ 0, 4 * sizeof(UINT64) };
    if (!readback || !frequency || FAILED(readback->Map(0, &range, &data)))
        return times;
    UINT64 ticks[4];
    std::memcpy(ticks, data, sizeof(ticks));
    const D3D12_RANGE written{ 0, 0 };
    readback->Unmap(0, &written);
    for (size_t i = 0; i < times.size(); ++i)
        if (ticks[i + 1] >= ticks[i])
            times[i] = static_cast<double>(ticks[i + 1] - ticks[i]) * 1000.0 / static_cast<double>(frequency);
    return times;
}

// Records the times of the run that just finished: of each stage on the model's queue, and of the copy queue's copies
// when the model ran on the other card. Each pair of timestamps is on one queue, so they share a clock. Call while the
// worker is idle, after a run that finished.
void Depth::RecordRunTimes()
{
    if (!engine)
        return;
    const std::array<double, 3> model = ReadTimes(engine->timerReadback.get(), engine->timerFrequency);
    Record(kCopyIn, model[0]);
    Record(kModel, model[1]);
    Record(kCopyOut, model[2]);
    if (model[1] >= 0)
        modelAverage = modelCount++ ? modelAverage + (model[1] - modelAverage) * Placement::kSmoothing : model[1];
    if (engine->other)
    {
        // The middle pair spans the other card's turn and the worker's wait, which are measured apart.
        const std::array<double, 3> bridge = ReadTimes(bridgeTimerReadback.get(), bridgeTimerFrequency);
        Record(kSend, bridge[0]);
        Record(kReturn, bridge[2]);
        Record(kAwait, awaitMs.load());
    }
    Record(kSubmit, workerMs.load() - (engine->other ? awaitMs.load() : 0));
}

// Throws as the failure would, when UNISHADE_DEPTH_FAULT asks for it at this count of loads or runs. What the other card
// lacks counts as lasting, as the real failure would.
void Depth::Act(Fault fault, unsigned count, const char* what)
{
    if (!Strikes(faults, fault, count))
        return;
    const std::string text = std::string(what) + " This failure was acted out, as UNISHADE_DEPTH_FAULT asks.";
    if (fault == Fault::OtherDevice || fault == Fault::OtherFence || fault == Fault::OtherMemory)
        throw Incompatible(text);
    throw std::runtime_error(text);
}

// Removes a device as a driver that restarts would, which Direct3D 12 can do for testing.
void Depth::RemoveDevice(ID3D12Device* removed)
{
    winrt::com_ptr<ID3D12Device5> testable;
    if (removed && SUCCEEDED(removed->QueryInterface(IID_PPV_ARGS(testable.put()))))
    {
        Log(UNISHADE_LOG_WARNING, "Removing a Direct3D 12 device, as UNISHADE_DEPTH_FAULT asks.");
        testable->RemoveDevice();
    }
}

// Lets the other card start the run UNISHADE_DEPTH_FAULT held back, once its time comes. The worker calls this while it
// waits for the other card and whenever it drains what was retired, so a run given up on still finishes later, as a
// slow card's would.
void Depth::OpenGate(Engine& held)
{
    // A gate that cannot be opened stays shut, as a card that hangs would.
    if (held.gate && !held.Removed() && held.gate->GetCompletedValue() < held.gateValue && Seconds() >= held.opensAt)
        static_cast<void>(held.gate->Signal(held.gateValue));
}

// Hands an engine over to be released once no graphics card uses it. Most are done already, or within the second this
// waits. One that is not, such as on a card that hangs without being removed, is kept, and the other card is not used
// again until it is released, so at most one such engine is kept. Releasing it any earlier could let the card write
// memory that was freed.
void Depth::Retire(std::unique_ptr<Engine> old)
{
    if (!old)
        return;
    if (old->model && !old->Removed())
    {
        if (FAILED(old->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(old->idle.put()))) ||
            FAILED(old->model->Queue()->Signal(old->idle.get(), 1)))
        {
            old->idle = nullptr;
            old->idleUnknown = true;
        }
    }
    if (old->other && bridgeFence)
    {
        old->bridge = bridgeFence;
        old->bridgeValue = bridgeValue;
    }
    if (old->idle)
        WaitFor(old->idle.get(), 1, 1000);
    if (old->bridge)
        WaitFor(old->bridge.get(), old->bridgeValue, 1000);
    if (old->Finished())
        return;
    old->ReleaseUnishadeSide();
    Log(UNISHADE_LOG_WARNING, "%s still has work it was given, so what that work uses is kept until it is done.",
        old->other ? otherName.c_str() : "Unishade's graphics card");
    if (old->other)
        otherRetired = true;
    retired.push_back(std::move(old));
}

void Depth::DrainRetired()
{
    for (const std::unique_ptr<Engine>& old : retired)
    {
        OpenGate(*old);
        old->ReleaseUnishadeSide();
    }
    const size_t kept = retired.size();
    std::erase_if(retired, [](const std::unique_ptr<Engine>& old) { return old->Finished(); });
    if (retired.size() < kept)
        Log(UNISHADE_LOG_INFO, "A graphics card finished the work it was given, so what that work used is released.");
    otherRetired = std::any_of(retired.begin(), retired.end(), [](const std::unique_ptr<Engine>& old) { return old->other; });
}

void Depth::SetStage(JobState next)
{
    stageSince = Seconds();
    stage = next;
}

// Runs the model on Unishade's card, behind the input on the same queue. Returns before the graphics card is done.
void Depth::RunHere(Engine& here, ID3D12Resource* inputTexture, ID3D12Resource* outputTexture)
{
    ID3D12CommandQueue* queue = here.model->Queue();
    winrt::check_hresult(queue->Wait(d3d12Fence.get(), inputValue));
    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(list->Reset(allocator.get(), nullptr));
    if (here.timerHeap)
        list->EndQuery(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    RecordCopy(list.get(), inputTexture, here.inputBuffer.get(), true);
    if (here.timerHeap)
        list->EndQuery(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    Execute(queue, list.get());
    here.model->Run();
    winrt::check_hresult(list->Reset(allocator.get(), nullptr));
    if (here.timerHeap)
        list->EndQuery(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
    RecordCopy(list.get(), outputTexture, here.outputBuffer.get(), false);
    if (here.timerHeap)
    {
        list->EndQuery(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);
        list->ResolveQueryData(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, here.timerReadback.get(), 0);
    }
    Execute(queue, list.get());
    if (Strikes(faults, Fault::Removed, runs))
        RemoveDevice(d3d12.get());
    winrt::check_hresult(queue->Signal(d3d12Fence.get(), inputValue + 1));
    outputQueued = inputValue + 1;
}

// Waits on the processor for the other card's output, checking every few milliseconds whether the main thread gave up
// on it or the card was removed. False then: the output never goes to Unishade's card. Waiting here rather than on
// Unishade's copy queue keeps that queue free of the other card, and costs the time the worker takes to wake, which
// the log's frame-to-result times include.
bool Depth::AwaitOther(Engine& other)
{
    // A run that was given up on can still set the event once its fence arrives, so the event is cleared first and the
    // fence read again after every wake.
    ResetEvent(otherEvent);
    winrt::check_hresult(other.fromOtherHere->SetEventOnCompletion(other.returned, otherEvent));
    for (;;)
    {
        OpenGate(other);
        if (WaitForSingleObject(otherEvent, 20) == WAIT_OBJECT_0 && other.fromOtherHere->GetCompletedValue() >= other.returned)
            break;
        if (cancel || other.Removed())
            return false;
    }
    // A removed card's fence reads as reached, which is not a finished output.
    return !other.Removed();
}

// Runs the model on the other card, in three steps that each wait for the one before. Unishade's copy queue puts the
// input in the shared heap once Direct3D 11 made it; the other card copies it into its own memory, runs the model and
// puts the output in the heap; once the worker saw that finish, the copy queue moves the output to the texture Direct3D
// 11 reads and signals the fence Direct3D 11 waits for. False when the output was given up on.
bool Depth::RunOnOther(Engine& other, ID3D12Resource* inputTexture, ID3D12Resource* outputTexture)
{
    PrepareBridge();
    winrt::check_hresult(bridgeQueue->Wait(d3d12Fence.get(), inputValue));
    ID3D12QueryHeap* bridgeTimer = bridgeTimerHeap.get();
    if (bridgeTimer)
        bridgeList->EndQuery(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    RecordCopy(bridgeList.get(), inputTexture, other.crossInput.get(), true);
    if (bridgeTimer)
    {
        bridgeList->EndQuery(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        bridgeList->ResolveQueryData(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, bridgeTimerReadback.get(), 0);
    }
    Execute(bridgeQueue.get(), bridgeList.get());
    winrt::check_hresult(bridgeQueue->Signal(other.toOther.get(), ++other.sent));
    winrt::check_hresult(bridgeQueue->Signal(bridgeFence.get(), ++bridgeValue));

    // The model's queue finished the run before this one, since the worker saw its output, so its allocator is free.
    ID3D12CommandQueue* queue = other.model->Queue();
    winrt::check_hresult(queue->Wait(other.toOtherThere.get(), other.sent));
    const FaultPlan* late = Strikes(faults, Fault::OtherLate, runs);
    if (other.gate && (late || Strikes(faults, Fault::OtherHang, runs)))
    {
        other.opensAt = late ? Seconds() + late->delayMs / 1000 : std::numeric_limits<double>::infinity();
        winrt::check_hresult(queue->Wait(other.gate.get(), ++other.gateValue));
        Log(UNISHADE_LOG_WARNING, "Holding %s back, as UNISHADE_DEPTH_FAULT asks.", otherName.c_str());
    }
    winrt::check_hresult(other.allocator->Reset());
    winrt::check_hresult(other.list->Reset(other.allocator.get(), nullptr));
    if (other.timerHeap)
        other.list->EndQuery(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    other.list->CopyBufferRegion(other.inputBuffer.get(), 0, other.thereInput.get(), 0, other.inputBytes);
    if (other.timerHeap)
        other.list->EndQuery(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    Execute(queue, other.list.get());
    other.model->Run();
    winrt::check_hresult(other.list->Reset(other.allocator.get(), nullptr));
    if (other.timerHeap)
        other.list->EndQuery(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
    other.list->CopyBufferRegion(other.thereOutput.get(), 0, other.outputBuffer.get(), 0, other.outputBytes);
    if (other.timerHeap)
    {
        other.list->EndQuery(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);
        other.list->ResolveQueryData(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, other.timerReadback.get(), 0);
    }
    Execute(queue, other.list.get());
    winrt::check_hresult(queue->Signal(other.fromOther.get(), ++other.returned));
    if (Strikes(faults, Fault::OtherRemoved, runs))
        RemoveDevice(other.device.get());
    if (Strikes(faults, Fault::Removed, runs))
        RemoveDevice(d3d12.get());

    SetStage(JobState::WaitingForOther);
    const auto waited = Clock::now();
    const bool arrived = AwaitOther(other);
    awaitMs = std::chrono::duration<double, std::milli>(Clock::now() - waited).count();
    if (!arrived)
        return false;

    SetStage(JobState::Returning);
    PrepareBridge();
    // Already reached, so the copy queue does not wait; it orders the copy after the other card's writes to the heap.
    winrt::check_hresult(bridgeQueue->Wait(other.fromOtherHere.get(), other.returned));
    if (bridgeTimer)
        bridgeList->EndQuery(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 2);
    RecordCopy(bridgeList.get(), outputTexture, other.crossOutput.get(), false);
    if (bridgeTimer)
    {
        bridgeList->EndQuery(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 3);
        bridgeList->ResolveQueryData(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 2, 2, bridgeTimerReadback.get(), 2 * sizeof(UINT64));
    }
    Execute(bridgeQueue.get(), bridgeList.get());
    winrt::check_hresult(bridgeQueue->Signal(d3d12Fence.get(), inputValue + 1));
    winrt::check_hresult(bridgeQueue->Signal(bridgeFence.get(), ++bridgeValue));
    outputQueued = inputValue + 1;
    return true;
}

// The worker's last task. A result already queued on Unishade's card is waited for briefly, since its textures go next.
// Engines go as Retire says; one a card still uses after two seconds is left to the system rather than freed under it,
// which keeps its memory until Unishade exits.
void Depth::Stop()
{
    if (outputQueued && d3d12Fence)
        WaitFor(d3d12Fence.get(), outputQueued, 1000);
    Retire(std::move(loading));
    Retire(std::move(engine));
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    for (DrainRetired(); !retired.empty() && Clock::now() < deadline; DrainRetired())
        if (retired.front()->idle)
            WaitFor(retired.front()->idle.get(), 1, 100);
        else
            Sleep(50);
    if (!retired.empty())
    {
        Log(UNISHADE_LOG_WARNING, "A graphics card still had work when Depth stopped, so the memory that work uses is left to the system.");
        for (std::unique_ptr<Engine>& old : retired)
            static_cast<void>(old.release());
        retired.clear();
    }
}

void Depth::Worker()
{
    winrt::com_ptr<ID3D12Resource> inputTexture, outputTexture;
    for (;;)
    {
        WaitForSingleObject(request, INFINITE);
        if (stopping)
        {
            Stop();
            return;
        }
        // A removed device doesn't stop depth. Update notices it and asks for a new one. Neither does a failure on the
        // other card, which sends the model back to Unishade's.
        const auto fail = [&](const std::string& text, bool permanent) {
            if (D3D12Removed())
                Log(UNISHADE_LOG_INFO, "A run failed on a removed Direct3D 12 device: %s", text.c_str());
            else if (requestOther || (engine && engine->other))
            {
                otherFailure = text;
                otherPermanent = permanent;
                otherFailed = true;
            }
            else
            {
                failure = text;
                failed = true;
            }
            // Whatever a card was given may still run, so what it uses waits in Retire.
            Retire(std::move(loading));
            if (engine && engine->other)
            {
                Retire(std::move(engine));
                runsOnOther = false;
            }
        };
        try
        {
            const auto started = Clock::now();
            DrainRetired();
            // While anything holds a removed device, every D3D12CreateDevice in this process fails. Release it, then
            // make a new one. Only on requests without input, because the main thread reads the fence during those.
            if (!inputValue && d3d12 && (!list || D3D12Removed()))
            {
                Log(UNISHADE_LOG_INFO, "Releasing the Direct3D 12 device: removed_reason=0x%08X.", static_cast<unsigned>(d3d12->GetDeviceRemovedReason()));
                Retire(std::move(engine));
                inputTexture = outputTexture = nullptr;
                ReleaseD3D12();
            }
            if (!d3d12)
                CreateD3D12();
            // An engine on the wrong card, a removed one or for another size goes before the model is built again.
            if (!inputValue && engine &&
                (engine->other != requestOther || (engine->other && engine->adapter != otherAdapter.get()) || engine->Removed() ||
                 engine->width != width || engine->height != height))
            {
                Retire(std::move(engine));
                runsOnOther = false;
            }
            if (!engine)
            {
                SetStage(JobState::Loading);
                ++loads;
                loading = requestOther ? CreateOtherEngine() : std::make_unique<Engine>();
                if (!loading->other)
                    loading->device = d3d12;
                Act(Fault::ModelLoad, loads, "The model could not be built.");
                loading->model = std::make_unique<DepthModel>();
                loading->model->Load(directory, kModelFile, width, height, loading->device.get());
                CreateTimer(*loading);
                loading->width = width;
                loading->height = height;
                engine = std::move(loading);
                runsOnOther = engine->other;
                modelWidth = width;
                modelHeight = height;
                halfInput = engine->model->HalfInput();
                halfOutput = engine->model->HalfOutput();
                Log(UNISHADE_LOG_INFO, "Model loaded on %s in %.0f ms: input=%dx%d, half_input=%d, half_output=%d.", ModelCard(),
                    std::chrono::duration<double, std::milli>(Clock::now() - started).count(), width, height, halfInput, halfOutput);
            }
            if (inputValue)
            {
                SetStage(JobState::Submitting);
                ++runs;
                Act(Fault::Submit, runs, "The graphics card did not take the model's run.");
                if (engine->boundVersion != version)
                {
                    inputTexture = outputTexture = nullptr;
                    winrt::check_hresult(d3d12->OpenSharedHandle(inputHandle, IID_PPV_ARGS(inputTexture.put())));
                    winrt::check_hresult(d3d12->OpenSharedHandle(outputHandle, IID_PPV_ARGS(outputTexture.put())));
                    const UINT64 inputSize = inputTexture->GetDesc().Height * kRowBytes;
                    const UINT64 outputSize = outputTexture->GetDesc().Height * kRowBytes;
                    engine->inputBuffer = CreateD3D12Buffer(engine->device.get(), inputSize);
                    engine->outputBuffer = CreateD3D12Buffer(engine->device.get(), outputSize);
                    if (engine->other)
                        CreateCrossBuffers(*engine, inputSize, outputSize);
                    engine->model->Bind(engine->inputBuffer.get(), engine->outputBuffer.get());
                    engine->boundVersion = version;
                }
                // Returns before Unishade's card is done. The main thread waits for the fence.
                if (!engine->other)
                    RunHere(*engine, inputTexture.get(), outputTexture.get());
                else if (!RunOnOther(*engine, inputTexture.get(), outputTexture.get()))
                    fail(engine->Removed() ? otherName + " stopped working, such as when its driver restarts."
                                           : otherName + " took too long to estimate depth, so its result was given up on.",
                         false);
            }
            workerMs = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
        }
        catch (const Incompatible& e)
        {
            fail(e.what(), true);
        }
        catch (const std::exception& e)
        {
            fail(e.what(), false);
        }
        catch (const winrt::hresult_error& e)
        {
            fail(winrt::to_string(e.message()) + " (" + Hex(e.code()) + ")", false);
        }
        SetStage(JobState::Idle);
        done = true;
    }
}

// Hands the worker a model size to build, or with value, an input that is ready once the fence reaches it.
void Depth::Request(uint64_t value)
{
    inputValue = value;
    requestedAt = Clock::now();
    slowRequestLogged = false;
    cancel = false;
    unresponsive = false;
    busy = true;
    SetEvent(request);
}

// Runs a shader with views in their registers, t0 to t3 and u0 to u4, and unbinds them after.
void Depth::Dispatch(size_t shader, std::array<ID3D11ShaderResourceView*, 4> views, std::array<ID3D11UnorderedAccessView*, 5> targets, UINT x, UINT y)
{
    ID3D11Buffer* constants[] = { sizes.get() };
    context->CSSetShader(shaders[shader].get(), nullptr, 0);
    context->CSSetConstantBuffers(0, 1, constants);
    context->CSSetShaderResources(0, static_cast<UINT>(views.size()), views.data());
    context->CSSetUnorderedAccessViews(0, static_cast<UINT>(targets.size()), targets.data(), nullptr);
    context->Dispatch(x, y, 1);
    views.fill(nullptr);
    targets.fill(nullptr);
    context->CSSetShaderResources(0, static_cast<UINT>(views.size()), views.data());
    context->CSSetUnorderedAccessViews(0, static_cast<UINT>(targets.size()), targets.data(), nullptr);
}

// Releases what is made for each frame and model size.
void Depth::ReleaseShared()
{
    stateView = nullptr;
    stateTarget = nullptr;
    state = nullptr;
    keysTarget = nullptr;
    keys = nullptr;
    outputView = nullptr;
    output = nullptr;
    guideView = nullptr;
    guideTarget = nullptr;
    guide = nullptr;
    inputTarget = nullptr;
    input = nullptr;
    for (HANDLE* handle : { &inputHandle, &outputHandle })
        if (*handle)
            CloseHandle(std::exchange(*handle, nullptr));
}

// Sizes the model to the frame's aspect ratio. What follows the model's size is made again once the model is built for
// it.
void Depth::Resize(const D3D11_TEXTURE2D_DESC& frame, int longest)
{
    size = longest;
    const ModelSize model = ModelSizeFor(frame.Width, frame.Height, longest);
    width = model.width;
    height = model.height;
    sourceWidth = frame.Width;
    sourceHeight = frame.Height;
    lastInput.reset();
    Log(UNISHADE_LOG_INFO, "Resized: source=%ux%u, model=%dx%d.", frame.Width, frame.Height, width, height);
    ReleaseShared();

    D3D11_TEXTURE2D_DESC copy = frame;
    copy.MipLevels = 1;
    copy.ArraySize = 1;
    copy.SampleDesc = { 1, 0 };
    copy.Usage = D3D11_USAGE_DEFAULT;
    copy.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    copy.CPUAccessFlags = 0;
    copy.MiscFlags = 0;
    frameCopy = nullptr;
    frameView = nullptr;
    winrt::check_hresult(device->CreateTexture2D(&copy, nullptr, frameCopy.put()));
    winrt::check_hresult(device->CreateShaderResourceView(frameCopy.get(), nullptr, frameView.put()));
}

// A texture the Direct3D 12 device opens, holding count values of the model's type in rows of kRowBytes.
void Depth::CreateSharedTexture(size_t count, bool half, UINT bind, winrt::com_ptr<ID3D11Texture2D>& texture, HANDLE& handle)
{
    const UINT rowWidth = kRowBytes / (half ? 2 : 4);
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = rowWidth;
    desc.Height = static_cast<UINT>((count + rowWidth - 1) / rowWidth);
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = half ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R32_FLOAT;
    desc.SampleDesc = { 1, 0 };
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = bind;
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
    winrt::check_hresult(device->CreateTexture2D(&desc, nullptr, texture.put()));
    winrt::check_hresult(texture.as<IDXGIResource1>()->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &handle));
}

// Makes what follows the model's size, once the model is built for it. DEPTH starts out at the far plane until the
// first estimate arrives.
void Depth::CreateShared()
{
    const size_t pixels = static_cast<size_t>(width) * height;
    CreateSharedTexture(3 * pixels, halfInput, D3D11_BIND_UNORDERED_ACCESS, input, inputHandle);
    CreateSharedTexture(pixels, halfOutput, D3D11_BIND_SHADER_RESOURCE, output, outputHandle);
    sharedHalfInput = halfInput;
    sharedHalfOutput = halfOutput;
    ++version;
    winrt::check_hresult(device->CreateUnorderedAccessView(input.get(), nullptr, inputTarget.put()));
    winrt::check_hresult(device->CreateShaderResourceView(output.get(), nullptr, outputView.put()));
    if (!fence)
        winrt::check_hresult(device->OpenSharedFence(fenceHandle, IID_PPV_ARGS(fence.put())));

    D3D11_BUFFER_DESC buffer{};
    buffer.ByteWidth = 16;
    buffer.Usage = D3D11_USAGE_DEFAULT;
    buffer.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    buffer.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    winrt::check_hresult(device->CreateBuffer(&buffer, nullptr, keys.put()));
    D3D11_UNORDERED_ACCESS_VIEW_DESC raw{};
    raw.Format = DXGI_FORMAT_R32_TYPELESS;
    raw.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    raw.Buffer.NumElements = 4;
    raw.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    winrt::check_hresult(device->CreateUnorderedAccessView(keys.get(), &raw, keysTarget.put()));

    buffer.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    buffer.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    buffer.StructureByteStride = 16;
    winrt::check_hresult(device->CreateBuffer(&buffer, nullptr, state.put()));
    winrt::check_hresult(device->CreateUnorderedAccessView(state.get(), nullptr, stateTarget.put()));
    winrt::check_hresult(device->CreateShaderResourceView(state.get(), nullptr, stateView.put()));
    const UINT zero[4] = {};
    context->ClearUnorderedAccessViewUint(stateTarget.get(), zero);

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = width;
    desc.Height = height;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc = { 1, 0 };
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    winrt::check_hresult(device->CreateTexture2D(&desc, nullptr, guide.put()));
    winrt::check_hresult(device->CreateUnorderedAccessView(guide.get(), nullptr, guideTarget.put()));
    winrt::check_hresult(device->CreateShaderResourceView(guide.get(), nullptr, guideView.put()));

    const float farPlane[4] = { 1, 1, 1, 1 };
    context->ClearUnorderedAccessViewFloat(depthTarget.get(), farPlane);
    const UINT values[8] = { sourceWidth, sourceHeight, static_cast<UINT>(width), static_cast<UINT>(height), kRowBytes / (halfInput ? 2 : 4),
                             kRowBytes / (halfOutput ? 2 : 4) };
    context->UpdateSubresource(sizes.get(), 0, nullptr, values, 0, 0);
}

// Turns the model's output into DEPTH, once the fence says it is ready. The frame copy and guide still hold the frame
// it was estimated from, since the next one is only copied after this.
void Depth::Publish()
{
    winrt::check_hresult(context->Wait(fence.get(), inputValue + 1));
    Stamp(kPublishStart);
    const UINT zero[4] = {};
    context->ClearUnorderedAccessViewUint(keysTarget.get(), zero);
    const UINT pixels = static_cast<UINT>(width * height);
    Dispatch(1, { nullptr, outputView.get() }, { nullptr, keysTarget.get() }, (pixels + 255) / 256, 1);
    Stamp(kPeakEnd);
    Dispatch(2, {}, { nullptr, keysTarget.get(), stateTarget.get() }, 1, 1);
    Stamp(kSmoothEnd);
    Dispatch(3, { frameView.get(), outputView.get(), stateView.get(), guideView.get() }, { nullptr, nullptr, nullptr, depthTarget.get() },
             (sourceWidth + 15) / 16, (sourceHeight + 15) / 16);
    Stamp(kUpsampleEnd);
}

void Depth::Record(Figure figure, double value)
{
    interval[figure].Add(value);
    total[figure].Add(value);
}

// Timing is only for the log and the controls, so a card that lacks the queries runs without it.
void Depth::CreateFrameTimers()
{
    if (!timing)
        return;
    D3D11_QUERY_DESC disjoint{ D3D11_QUERY_TIMESTAMP_DISJOINT };
    D3D11_QUERY_DESC stamp{ D3D11_QUERY_TIMESTAMP };
    for (FrameTimer& timer : frameTimers)
    {
        if (FAILED(device->CreateQuery(&disjoint, timer.disjoint.put())))
            return;
        for (winrt::com_ptr<ID3D11Query>& query : timer.stamps)
            if (FAILED(device->CreateQuery(&stamp, query.put())))
                return;
    }
    timed = true;
}

// Takes a timestamp at a point of this frame's work. The frame's timer is started at its first point, so frames with no
// work take none. A timer whose last frame was not read yet is taken over, and that frame goes unmeasured.
void Depth::Stamp(Point point)
{
    if (!timed)
        return;
    FrameTimer& timer = frameTimers[frameTimer];
    if (!timer.open)
    {
        if (timer.pending)
            ++timersMissed;
        timer.pending = false;
        timer.used = 0;
        timer.open = true;
        context->Begin(timer.disjoint.get());
    }
    context->End(timer.stamps[point].get());
    timer.used |= 1u << point;
}

void Depth::EndFrameTimer()
{
    FrameTimer& timer = frameTimers[frameTimer];
    if (!timer.open)
        return;
    context->End(timer.disjoint.get());
    timer.open = false;
    timer.pending = true;
    frameTimer = (frameTimer + 1) % frameTimers.size();
}

// Records the stages of every frame whose timestamps arrived, without waiting for the graphics card, unless wait is set,
// as when Depth stops.
void Depth::CollectFrameTimers(bool wait)
{
    if (!timed)
        return;
    const auto deadline = Clock::now() + std::chrono::milliseconds(200);
    const UINT flags = wait ? 0 : D3D11_ASYNC_GETDATA_DONOTFLUSH;
    static constexpr struct
    {
        Figure figure;
        Point from, to;
    } kStages[] = { { kPeak, kPublishStart, kPeakEnd }, { kSmooth, kPeakEnd, kSmoothEnd }, { kUpsample, kSmoothEnd, kUpsampleEnd },
                    { kCopy, kCopyStart, kCopyEnd }, { kPreprocess, kCopyEnd, kPreprocessEnd } };
    for (FrameTimer& timer : frameTimers)
    {
        if (!timer.pending)
            continue;
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT clock{};
        HRESULT ready;
        while ((ready = context->GetData(timer.disjoint.get(), &clock, sizeof(clock), flags)) == S_FALSE && wait && Clock::now() < deadline)
            Sleep(1);
        if (ready != S_OK)
            continue;
        std::array<UINT64, kPoints> ticks{};
        bool complete = true;
        for (size_t point = 0; point < kPoints; ++point)
            if (timer.used & (1u << point))
                complete &= context->GetData(timer.stamps[point].get(), &ticks[point], sizeof(UINT64), flags) == S_OK;
        if (!complete)
            continue;
        timer.pending = false;
        // A disjoint frame had its clock change speed, such as when the card changed its clock, so its times say nothing.
        if (clock.Disjoint || !clock.Frequency)
            continue;
        for (const auto& span : kStages)
            if ((timer.used & (1u << span.from)) && (timer.used & (1u << span.to)) && ticks[span.to] >= ticks[span.from])
                Record(span.figure, static_cast<double>(ticks[span.to] - ticks[span.from]) * 1000.0 / static_cast<double>(clock.Frequency));
    }
}

// Writes to the log what Depth measured since the last such line, then starts over. It is written every half minute,
// and sooner when results start to come from another card.
void Depth::LogInterval()
{
    if (const uint64_t estimates = interval[kLatency].Count())
    {
        const auto mean = [&](Figure figure) { return interval[figure].Mean(); };
        Log(UNISHADE_LOG_INFO,
            "%llu estimates in %lld s on %s, %.1f ms each from frame to result (%.1f in 95%%), %.1f ms to hand over, %.1f ms for the model. "
            "On Unishade's card a frame took %.2f ms to copy and shrink, and %.2f ms to make DEPTH. DEPTH's frame was %.0f ms old as effects "
            "read it (%.0f in 95%%). Since starting: %llu frames skipped while the model ran, %llu results dropped as stale, %llu failures "
            "of the other card.",
            static_cast<unsigned long long>(estimates),
            static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - statisticsSince).count()),
            intervalCard.c_str(), mean(kLatency), interval[kLatency].Percentile(0.95), mean(kSubmit), mean(kModel),
            mean(kCopy) + mean(kPreprocess), mean(kPeak) + mean(kSmooth) + mean(kUpsample), mean(kAge), interval[kAge].Percentile(0.95),
            skipped, discarded, otherFailures);
    }
    statisticsSince = Clock::now();
    for (Series& series : interval)
        series.Clear();
}

// Writes to the log what Depth measured since it started, for depth_check and for reports of problems.
void Depth::LogFigures()
{
    Log(UNISHADE_LOG_INFO, "Since starting: %llu results became DEPTH, %llu frames were skipped while the model ran, %llu results were dropped as stale, "
                           "%llu failures of the other card, %llu frames went untimed.",
        static_cast<unsigned long long>(total[kLatency].Count()), skipped, discarded, otherFailures, timersMissed);
    for (size_t figure = 0; figure < kFigures; ++figure)
        if (const Series& series = total[figure]; series.Count())
            Log(UNISHADE_LOG_INFO, "Since starting, %s took %.3f ms on average, %.3f ms in the middle, %.3f ms in 95%% and %.3f ms at most, over %llu.",
                kFigureNames[figure], series.Mean(), series.Percentile(0.5), series.Percentile(0.95), series.Max(),
                static_cast<unsigned long long>(series.Count()));
}

void Depth::LogState()
{
    const double pendingMs = busy ? std::chrono::duration<double, std::milli>(Clock::now() - requestedAt).count() : 0;
    // The worker may still be creating its fence during the first model-only request.
    const bool fenceReady = !busy || done || inputValue;
    Log(UNISHADE_LOG_INFO, "State: busy=%d, worker_done=%d, pending_ms=%.2f, worker_submit_ms=%.2f, input_fence=%llu, completed_fence=%llu, "
                           "source=%ux%u, model=%dx%d, resource_version=%u.",
        busy.load(), done.load(), pendingMs, workerMs.load(), inputValue, fenceReady && d3d12Fence ? d3d12Fence->GetCompletedValue() : 0,
        sourceWidth, sourceHeight, width, height, version);
}

// Unishade's images and fence, again whenever it makes them again. The textures it made are empty.
void Depth::Open(const UnishadeFrame& frame)
{
    color = nullptr;
    depth = nullptr;
    depthTarget = nullptr;
    hostFence = nullptr;
    winrt::check_hresult(device->OpenSharedFence(frame.fence, IID_PPV_ARGS(hostFence.put())));
    winrt::check_hresult(device->OpenSharedResource1(frame.color.handle, IID_PPV_ARGS(color.put())));
    winrt::check_hresult(device->OpenSharedResource1(frame.depth.handle, IID_PPV_ARGS(depth.put())));
    winrt::check_hresult(device->CreateUnorderedAccessView(depth.get(), nullptr, depthTarget.put()));
    generation = frame.generation;
    lastInput.reset();
    // DEPTH starts over at the far plane, so it has no frame until the next result.
    publishedFrom = -1;
}

void Depth::Frame(const UnishadeFrame& frame)
{
    if (!frame.color.handle || !frame.depth.handle || !frame.fence)
        throw std::runtime_error("Unishade gave it no picture or no depth to write.");
    const bool opened = frame.generation != generation;
    if (opened)
        Open(frame);
    winrt::check_hresult(context->Wait(hostFence.get(), frame.wait));
    if (opened)
    {
        const float farPlane[4] = { 1, 1, 1, 1 };
        context->ClearUnorderedAccessViewFloat(depthTarget.get(), farPlane);
    }
    CollectFrameTimers(false);
    wantedKind = static_cast<OtherKind>(std::clamp(static_cast<int>(frame.settings[kOtherGpuSetting][0]), 0, 3));
    const auto choice = static_cast<GpuChoice>(std::clamp(static_cast<int>(frame.settings[kModelGpuSetting][0]), 0, 2));
    Update(color.get(), frame.picture, LongestSide(frame), choice, frame.settings[kModelGpuWaitSetting][0]);
    EndFrameTimer();
    // Effects read DEPTH after this, so this is how far it trails the picture when they do: how long ago its picture was
    // last shown, which is none while it still is, however long ago depth was made, as in a still scene.
    const double now = Seconds();
    if (busy && frame.picture == job.picture)
        jobShownAt = now;
    if (publishedFrom >= 0)
    {
        if (frame.picture == publishedPicture)
            publishedShownAt = now;
        Record(kAge, (now - publishedShownAt) * 1000);
    }
    winrt::check_hresult(context->Signal(hostFence.get(), frame.signal));
    context->Flush();
}

// Notices a stage of the estimate in flight that goes on too long while the worker is inside it. Waiting for the other
// card is cancelled, which the worker sees within milliseconds. A stage inside a call the worker cannot leave, such as
// building the model or a driver that hangs, can only be reported; DEPTH keeps its last result meanwhile.
void Depth::WatchStall()
{
    const double now = Seconds();
    const Stall verdict = CheckStall(stage.load(), now - stageSince.load(), cancel ? now - cancelledAt : -1);
    if (verdict == Stall::Cancel && !cancel)
    {
        cancelledAt = now;
        cancel = true;
        Log(UNISHADE_LOG_INFO, "Giving up on the result %s has had for %.1f s.", otherName.c_str(), now - stageSince.load());
    }
    else if (verdict == Stall::Unresponsive && !unresponsive)
    {
        unresponsive = true;
        lastFailure = "Depth's worker has not come back from the graphics driver, so depth keeps its last result.";
        Log(UNISHADE_LOG_WARNING, "Depth's worker has been stuck for %.0f s in stage %d, inside a call it cannot leave. Depth keeps its last result, "
                                  "and closing Unishade waits for the call too.",
            now - stageSince.load(), static_cast<int>(stage.load()));
    }
}

// Gives up on the other card's run or its setting up, without publishing anything, and keeps the model off that card
// for a while, or for good when the card lacks something the model needs. The worker already retired what the other
// card was using.
void Depth::AbandonOther(const std::string& reason, bool permanent)
{
    done = false;
    busy = false;
    otherFailed = false;
    lastInput.reset();
    ++otherFailures;
    lastFailure = reason;
    placement.Fail(reason, Seconds(), permanent);
    Log(UNISHADE_LOG_WARNING, "%s Depth runs on Unishade's graphics card %s.", reason.c_str(), permanent ? "from now on" : "for now");
}

// Estimates depth for the frame on the worker and publishes the newest result to DEPTH. Frames that arrive while an
// estimate is in progress are skipped. The same picture again still publishes a completed result. A result made for
// other images, sizes or textures than the frame's is dropped, as depth_job.h says.
void Depth::Update(ID3D11Texture2D* source, uint64_t picture, int longest, GpuChoice choice, double limitMs)
{
    D3D11_TEXTURE2D_DESC desc{};
    source->GetDesc(&desc);
    if (busy)
    {
        if (!lastSeen || *lastSeen != picture)
            ++skipped;
        lastSeen = picture;
        if (!slowRequestLogged && Clock::now() - requestedAt >= std::chrono::seconds(2))
        {
            slowRequestLogged = true;
            LogState();
        }
        if (!done)
        {
            WatchStall();
            return;
        }
        if (failed)
            throw std::runtime_error(failure);
        if (otherFailed)
            AbandonOther(otherFailure, otherPermanent);
        // GetCompletedValue returns UINT64_MAX on a removed device. Only Unishade's card is left to finish here: the
        // worker queues the copy back only once it saw the other card's output.
        else if (inputValue && d3d12Fence->GetCompletedValue() < inputValue + 1)
            return;
        else
        {
            done = false;
            busy = false;
            // Nothing is left to publish to after the device was lost.
            if (inputValue && input && !D3D12Removed())
            {
                const JobKey now{ generation, picture, desc.Width, desc.Height, width, height, version };
                if (!Publishable(job, now))
                {
                    ++discarded;
                    lastInput.reset();
                }
                else
                {
                    Publish();
                    const double latency = std::chrono::duration<double, std::milli>(Clock::now() - requestedAt).count();
                    if (intervalCard != ModelCard())
                    {
                        if (!intervalCard.empty())
                            LogInterval();
                        intervalCard = ModelCard();
                    }
                    Record(kLatency, latency);
                    RecordRunTimes();
                    placement.Observe(latency);
                    latencyAverage = latencyCount++ ? latencyAverage + (latency - latencyAverage) * Placement::kSmoothing : latency;
                    publishedAt = Seconds();
                    publishedFrom = publishedAt - latency / 1000;
                    publishedPicture = job.picture;
                    publishedShownAt = jobShownAt;
                    ++rateCount;
                    if (publishedAt - rateSince >= 2)
                    {
                        updateRate = rateCount / (publishedAt - rateSince);
                        rateSince = publishedAt;
                        rateCount = 0;
                    }
                }
            }
        }
    }
    if (Clock::now() - statisticsSince >= kStatisticsInterval)
        LogInterval();

    // The shared textures and fence belong to the removed device. Asking for the model again makes the worker create a
    // new device first. CreateShared opens its fence after that.
    if (D3D12Removed())
    {
        ReleaseShared();
        fence = nullptr;
        modelWidth = modelHeight = 0;
    }

    // Only between runs, so a run never has its model moved under it. Building the model again keeps DEPTH as it is
    // meanwhile, so moving it does not flash. While the other card still has work it was given, it is not used again.
    ChooseOther(wantedKind);
    placement.SetUnavailable(otherRetired ? otherName + " is still finishing work it was given." : otherUnavailable);
    const bool available = otherAdapter && !otherRetired;
    const bool other = placement.Decide(choice, limitMs, available, Seconds()) == Where::Other;
    if (other != requestOther)
    {
        Log(UNISHADE_LOG_INFO, "The model moves to %s%s%s", other ? otherName.c_str() : "Unishade's graphics card",
            placement.Reason().empty() ? "." : ": ", placement.Reason().c_str());
        requestOther = other;
        modelWidth = modelHeight = 0;
        lastInput.reset();
        latencyCount = modelCount = 0;
    }

    if (desc.Width != sourceWidth || desc.Height != sourceHeight || size != longest)
    {
        Resize(desc, longest);
        placement.Restart();
        latencyCount = modelCount = 0;
    }
    if (lastInput && *lastInput == picture)
        return;
    // The worker builds the model for each size, which tells what types it takes.
    if (modelWidth != width || modelHeight != height)
    {
        Request(0);
        return;
    }
    if (input && (halfInput != sharedHalfInput || halfOutput != sharedHalfOutput))
        ReleaseShared();
    if (!input)
        CreateShared();

    Stamp(kCopyStart);
    context->CopyResource(frameCopy.get(), source);
    Stamp(kCopyEnd);
    Dispatch(0, { frameView.get() }, { inputTarget.get(), nullptr, nullptr, nullptr, guideTarget.get() }, (width + 15) / 16, (height + 15) / 16);
    Stamp(kPreprocessEnd);
    fenceValue += 2;
    winrt::check_hresult(context->Signal(fence.get(), fenceValue - 1));
    job = JobKey{ generation, picture, desc.Width, desc.Height, width, height, version };
    lastSeen = picture;
    Request(fenceValue - 1);
    lastInput = picture;
}

// What the controls under Depth's settings say: the graphics cards, where the model runs and why, and how depth is
// doing. Everything it reads belongs to the main thread or is atomic.
void Depth::Ui(const UnishadeUi& ui)
{
    ui.heading(&ui, "Graphics cards");
    for (size_t i = 0; i < adapters.size(); ++i)
    {
        const Adapter& listed = adapters[i];
        const char* kind = listed.software ? "software" : !listed.usable ? "no DirectX 12" : listed.integrated ? "built into the processor" : "dedicated";
        const char* role = listed.unishade                          ? "Unishade draws with it."
                           : listed.software                        ? "Drawn by the processor, so the model does not run on it."
                           : !listed.usable                         ? "The model cannot run on it."
                           : adapterObjects[i] == otherAdapter      ? "The model can move to it."
                                                                    : "The Other graphics card setting picks another card.";
        // What the system lets it use now, which can be less than it has while other programs hold some.
        char budget[96] = "";
        if (winrt::com_ptr<IDXGIAdapter3> current = adapterObjects[i].try_as<IDXGIAdapter3>())
        {
            DXGI_QUERY_VIDEO_MEMORY_INFO local{};
            if (SUCCEEDED(current->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)))
                std::snprintf(budget, sizeof(budget), ", %llu of %llu MB in use", static_cast<unsigned long long>(local.CurrentUsage >> 20),
                              static_cast<unsigned long long>(local.Budget >> 20));
        }
        char line[512];
        std::snprintf(line, sizeof(line), "%s (%s%s): %s", listed.name.c_str(), kind, budget, role);
        ui.text(&ui, line);
    }
    // The cards the model can move to, to pick from when the setting asks for a picked one. Picking saves it at once.
    // None comes first, and stands for a saved card this computer no longer has, so the saved pick is only replaced
    // when the user picks another.
    if (otherKind == OtherKind::Picked && !testedOther)
    {
        std::string choices = "None";
        choices += '\0';
        std::vector<std::string> ids;
        int32_t value = 0;
        for (const Adapter& listed : adapters)
            if (!listed.unishade && !listed.software && listed.usable)
            {
                ids.push_back(AdapterId(listed));
                if (ids.back() == picked)
                    value = static_cast<int32_t>(ids.size());
                choices += listed.name + (listed.integrated ? " (built into the processor)" : " (dedicated)");
                choices += '\0';
            }
        choices += '\0';
        if (ids.empty())
            ui.text(&ui, "There is no other graphics card to pick.");
        else if (ui.choice(&ui, "Picked graphics card", &value, choices.c_str()))
        {
            picked = value > 0 ? ids[std::min(static_cast<size_t>(value), ids.size()) - 1] : std::string();
            pickedChanged = true;
            FILE* file = nullptr;
            if (_wfopen_s(&file, PickedFile().c_str(), L"w") == 0 && file)
            {
                std::fprintf(file, "%s\n", picked.c_str());
                std::fclose(file);
            }
            else
                lastFailure = "The graphics card picked could not be saved, so it has to be picked again when Unishade starts.";
        }
    }
    const std::string where = requestOther != runsOnOther
                                  ? "The model is moving to " + (requestOther ? otherName : std::string("Unishade's graphics card")) + "."
                                  : std::string("The model runs on ") + ModelCard() + ".";
    ui.text(&ui, where.c_str());
    if (!placement.Reason().empty())
        ui.text(&ui, placement.Reason().c_str());
    char line[256];
    if (latencyCount)
    {
        if (modelCount)
            std::snprintf(line, sizeof(line), "Depth takes %.0f ms from frame to result, of which the model takes %.1f ms on its graphics card.",
                          latencyAverage, modelAverage);
        else
            std::snprintf(line, sizeof(line), "Depth takes %.0f ms from frame to result.", latencyAverage);
        ui.text(&ui, line);
    }
    if (publishedFrom >= 0)
    {
        std::snprintf(line, sizeof(line), "Depth updates %.1f times a second. The depth shown is from a frame %.0f ms old.", updateRate,
                      (Seconds() - publishedFrom) * 1000);
        ui.text(&ui, line);
    }
    if (total[kAge].Count())
    {
        std::snprintf(line, sizeof(line), "Effects get depth that trails the picture by %.0f ms on average and %.0f ms in 95%% of frames, by none once it stops.",
                      total[kAge].Mean(), total[kAge].Percentile(0.95));
        ui.text(&ui, line);
    }
    if (total[kCopy].Count() || total[kUpsample].Count())
    {
        const auto mean = [&](Figure figure) { return total[figure].Mean(); };
        std::snprintf(line, sizeof(line),
                      "On Unishade's graphics card, a new input takes %.2f ms to copy and %.2f ms to shrink, and a result %.2f ms to become DEPTH.",
                      mean(kCopy), mean(kPreprocess), mean(kPeak) + mean(kSmooth) + mean(kUpsample));
        ui.text(&ui, line);
    }
    if (runsOnOther && total[kAwait].Count())
    {
        if (total[kSend].Count())
            std::snprintf(line, sizeof(line), "The worker waits %.1f ms for the other card's result, and copies take %.2f ms there and %.2f ms back.",
                          total[kAwait].Mean(), total[kSend].Mean(), total[kReturn].Mean());
        else
            std::snprintf(line, sizeof(line), "The worker waits %.1f ms for the other card's result.", total[kAwait].Mean());
        ui.text(&ui, line);
    }
    if (discarded || otherFailures)
    {
        std::snprintf(line, sizeof(line), "Since starting: %llu results dropped as stale, %llu failures of the other card.", discarded, otherFailures);
        ui.text(&ui, line);
    }
    if (!lastFailure.empty())
    {
        const std::string text = "Last problem: " + lastFailure;
        ui.text(&ui, text.c_str());
    }
}

void Fill(char* error, size_t errorSize, const std::string& message)
{
    if (error && errorSize)
        std::snprintf(error, errorSize, "%s", message.c_str());
}

void* Create(const UnishadeHost* host, char* error, size_t errorSize)
{
    try
    {
        return new Depth(*host);
    }
    catch (const std::exception& e)
    {
        Fill(error, errorSize, e.what());
    }
    catch (const winrt::hresult_error& e)
    {
        Fill(error, errorSize, "Direct3D failed: " + winrt::to_string(e.message()));
    }
    return nullptr;
}

bool RunFrame(void* addon, const UnishadeFrame* frame, char* error, size_t errorSize)
{
    try
    {
        static_cast<Depth*>(addon)->Frame(*frame);
        return true;
    }
    catch (const std::exception& e)
    {
        Fill(error, errorSize, e.what());
    }
    catch (const winrt::hresult_error& e)
    {
        Fill(error, errorSize, "Direct3D failed: " + winrt::to_string(e.message()));
    }
    return false;
}

void Destroy(void* addon)
{
    delete static_cast<Depth*>(addon);
}

void RunUi(void* addon, const UnishadeUi* ui)
{
    static_cast<Depth*>(addon)->Ui(*ui);
}

const UnishadeAddon kAddon = {
    sizeof(UnishadeAddon),
    UNISHADE_API_VERSION,
    UNISHADE_WRITES_DEPTH,
    static_cast<uint32_t>(std::size(kSettings)),
    kSettings,
    sizeof(UnishadeSetting),
    Create,
    Destroy,
    RunFrame,
    nullptr,
    nullptr,
    RunUi,
};
} // namespace

extern "C" UNISHADE_ADDON_EXPORT const UnishadeAddon* UnishadeGetAddon(void)
{
    return &kAddon;
}
