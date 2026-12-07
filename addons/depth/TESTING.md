# Testing Depth on other graphics cards

Depth can move its model to a second graphics card, such as the one built into the processor of a laptop that also has a dedicated one. So far that has only been checked on a computer with one card standing in for two, so these are the steps for someone with two real cards to measure it. Depth has also only been measured on one dedicated NVIDIA card, so step 3 is for a computer whose games run on a card built into the processor, such as an Intel Iris Xe or Arc or an AMD Radeon 680M or 780M. Everything runs in `depth_check`, which loads the add-on as Unishade does, without a window and without a game. No game is touched.

## What you need

- Windows 10 or 11 with two graphics cards that both have DirectX 12, such as an Intel or AMD card built into the processor and an NVIDIA or AMD dedicated one. For step 3 alone, one card built into the processor is enough.
- A build of Unishade with the Depth add-on and `depth_check`:

  ```powershell
  cmake --build build --config Release --target depth_addon depth_check
  ```

- A folder holding `Depth.dll` from the build together with the files the add-on downloads: `onnxruntime.dll`, `DirectML.dll`, `depth-anything-v2-small.onnx` and `depth-anything-v2-small-fp32.onnx`. Installing Depth from Unishade's Add-ons page puts them all in one folder.
- A picture to run through it, such as `website\src\assets\shots\game-before.jpg`.

While measuring, close games, video, browsers and anything else that uses a graphics card, keep a laptop plugged in, and keep the same power plan for every run. Measurements from runs that shared a card with other work can't be compared.

## 1. Find out which card is which

Run it once:

```powershell
build\Release\depth_check.exe <add-on folder>\Depth.dll <add-on folder> website\src\assets\shots\game-before.jpg out\cards --frames 10 --hold 10
```

The add-on writes a `Graphics card:` line for each card, with its name, its identity (vendor, device and subsystem), its LUID, its memory, whether it is built into the processor, and `Unishade draws with it` on the card `depth_check` draws with. `depth_check` draws with the first card Windows lists. If that is not the card you want the game on, set `depth_check.exe` to that card under Windows' graphics settings and check the line again. Note both cards' lines and driver versions.

The first time the model runs on a card with a driver, the add-on times it with half-precision and with full-precision weights, logs both times and keeps the faster in `Depth model precision.txt` in Unishade's data folder. Note those lines too. Delete that file to have it time them again. `--precision 1` or `--precision 2` runs half or full precision without timing, as Model precision does, and `$env:UNISHADE_DEPTH_PRECISION` set to `half` or `full` does the same whatever the setting. `--rate N` sets Most estimates a second, which is 10 when left out, and `--rate 0` lifts the limit.

`$env:UNISHADE_DEPTH_PIPELINE = "1"` tries an experimental schedule on Unishade's card: the next estimate is handed over just before the one in flight is expected to be done, so the model starts on it without waiting for the next frame to notice. `"2"` hands it over as soon as possible instead, which keeps the model busier but starts it from an older frame. The log says how many estimates went that way, and `from the request to the model's card starting on the input` shows how long they waited.

`$env:UNISHADE_DEPTH_MOTION = "1"` tries an experimental way to keep depth in step with a moving picture. Between estimates, the add-on finds how far the whole picture has moved since the frame the last estimate came from, and moves that depth by the same amount. `"global"` does the same. That only follows motion of the whole picture, such as a camera pan, and leaves depth where it was after a scene cut or on a picture without detail. `"local"` also finds how far each block of 64 by 64 pixels moved, for something moving across still ground, and where no block's motion brings back anything like a pixel, as where the ground came into view behind something that moved, it takes the farthest depth they bring. With `--scroll`, `Depth trailed` in the summary shows how far depth was behind the picture, and the summary says how far depth was from rest where the picture had just come into view at its edge, which has no depth to move and takes the depth at the edge of the last estimate's frame; the log says what share of the picture that was. With `--part` the summary says how far depth was from rest on the moving part and where it just uncovered the background. The log says how long each step of following motion took, on how many frames it ran, since a picture that stays with depth that stays needs none, and how often the motion it found was trusted, ambiguous, too flat to tell, further than the search reaches or matched nothing. The search looks at a quarter of the luminance first, which reaches about 190 pixels each way, and then at the full luminance around the best of it; `$env:UNISHADE_DEPTH_SEARCH = "full"` tries every shift at the full luminance instead, which reaches 96 pixels, to compare against. Two frames in a row that match nothing are taken as a scene cut: the depth is no longer moved, a result estimated before the cut is dropped, and the new scene is estimated at once. `--cut` with a different picture, such as `website\src\assets\shots\menu.jpg`, and `--cut-at` show how depth recovers after one, and the log says how many cuts were found.

## 2. Measure where the model runs

Each configuration runs five times in performance mode, which leaves depth unread so the frame times are the add-on's alone. Run them one after another, never two at once.

```powershell
$check = "build\Release\depth_check.exe"
$folder = "<add-on folder>"
$image = "website\src\assets\shots\game-before.jpg"
$common = @("--mode", "performance", "--repeat", "5", "--frames", "300", "--scroll", "2", "--hold", "60", "--csv", "out\runs.csv")
& $check none $folder $image out\none @common
& $check "$folder\Depth.dll" $folder $image out\unishade --gpu 0 @common
& $check "$folder\Depth.dll" $folder $image out\builtin --gpu 2 --other 1 @common
& $check "$folder\Depth.dll" $folder $image out\dedicated --gpu 2 --other 2 @common
& $check "$folder\Depth.dll" $folder $image out\auto --gpu 1 @common
```

`--gpu` is Run the model on: 0 for Unishade's card, 1 for another card when it keeps up, 2 for another card. `--other` is Other graphics card: 1 for the one built into the processor, 2 for a dedicated one. A configuration whose card isn't there says so in the log and keeps the model on Unishade's card.

Then the same with work like a game's on Unishade's card before every frame, which shows how much Depth holds a game up. `--load 8` sizes that work to take 8 ms alone:

```powershell
& $check none $folder $image out\load-none --load 8 @common
& $check "$folder\Depth.dll" $folder $image out\load-unishade --gpu 0 --load 8 @common
& $check "$folder\Depth.dll" $folder $image out\load-builtin --gpu 2 --other 1 --load 8 @common
```

To repeat the whole set in a rotating order, so that heat and clock changes fall on every configuration alike, run the set again with the lines in another order. Five sets give the spread from run to run.

## 3. Measure a card built into the processor

Such a card shares the computer's memory and power with the processor, so the model may run slower than on a dedicated card, and half precision may help more there. Delete `Depth model precision.txt` from Unishade's data folder first, so the add-on times both precisions on this card, and note the two times it logs.

Then run each precision with each limit on estimates a second, with work like a game's that takes 8 ms alone, counting the frames that would have missed 60 frames a second. `--rate 0` lifts the limit. Run them one after another, never two at once, and run the whole set three times in a different order each time:

```powershell
$common = @("--mode", "performance", "--frames", "300", "--scroll", "2", "--hold", "60", "--load", "8", "--deadline", "16.7", "--csv", "out\builtin.csv")
& $check none $folder $image out\b-none @common
foreach ($precision in 1, 2) {
    foreach ($rate in 0, 5, 10, 15) {
        & $check "$folder\Depth.dll" $folder $image "out\b-p$precision-r$rate" --gpu 0 --precision $precision --rate $rate @common
    }
}
```

If the 8 ms of work alone already misses 60 frames a second on this card, use `--load 4`. Each line of `out\builtin.csv` ends with the share of frames that missed, and each run's log says how often results became depth and how far depth trailed the picture.

## 4. Check how it fails

These make the add-on act out a failure, as `depth_fault.h` describes, and are only simulations of one:

```powershell
$env:UNISHADE_DEPTH_FAULT = "other-removed@4"
& $check "$folder\Depth.dll" $folder $image out\removed --gpu 2 --other 1 --frames 120 --hold 600
$env:UNISHADE_DEPTH_FAULT = "other-hang@4"
& $check "$folder\Depth.dll" $folder $image out\hang --gpu 2 --other 1 --frames 120 --hold 600 --wait-depth 0
$env:UNISHADE_DEPTH_FAULT = "other-late@4:2000"
& $check "$folder\Depth.dll" $folder $image out\late --gpu 2 --other 1 --frames 120 --hold 600
Remove-Item Env:UNISHADE_DEPTH_FAULT
```

`output-` plans replace what the model returns with made-up values before it becomes depth, such as `output-nan@3` for the third result, or `output-zeros@1+` for every one. `depth_fault.h` lists them. A result that can't be used should leave depth as it was, and three in a row from the other card should send the model back to Unishade's card. `depth_check` says what range of depth it read and fails if any value isn't a number between 0 and 1.

After `other-removed`, the log should say the device was released and the model loaded again. After `other-hang`, it should say the model went back to Unishade's card and, at the end, that work was left to the system. After `other-late`, the late result should still become depth.

If Windows' optional feature Graphics Tools is installed, `$env:UNISHADE_DEPTH_DEBUG = "1"` before a run has Direct3D's debug layers check everything the add-on does on both cards. The add-on logs what they find, and at the end how many errors and warnings there were. Runs are slower with it, so leave it out of the measurements in step 2.

A real failure of the other card can only be made by hand, and changes the system, so do it only on a computer you may change: start a run with `--hold 3000` and, while it holds, disable the other card in Device Manager, then enable it again after it ends. Note what the log says, and whether `depth_check` ended on its own.

## 5. What to send

- `out\runs.csv`, `out\builtin.csv` and every `out\*\frames.csv`.
- The console output of each run, which holds the add-on's log, including the summary it writes when it stops.
- Both cards' `Graphics card:` lines, their driver versions and whether the computer is a laptop.

The logs hold the cards' names and identities and nothing about you or your files.
