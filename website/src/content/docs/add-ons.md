---
title: Add-ons
description: Unishade's add-ons, and add-ons from other people.
order: 4
---

Add-ons work on the game's picture, before effects run or after, and can add settings and controls of their own. **Add-ons** at the top of the Unishade window lists them, each with its version and who made it.

![The Add-ons window](./images/add-ons.png)

Unishade's own:

- **Depth** estimates how far everything in the picture is. Ambient occlusion, depth of field, fog and other effects that use depth need it. It costs some frame rate. It runs on Windows and on Macs with Apple silicon and macOS 14 or newer.
- **DLSS5** runs NVIDIA's DLSS neural rendering on the picture. It needs Windows and an NVIDIA RTX graphics card.

Unishade's own add-ons come out on their own, apart from Unishade, so a new version of one needs no new Unishade. When you open the Add-ons page, Unishade asks GitHub which ones there are, so the first time it needs a connection to list them.

Click **Install** on one to download it, then use its switch to turn it on or off. When a newer version of an add-on is out, the one you have keeps working and shows **Update**. A beta of Unishade is offered betas of the add-ons too.

## Settings

An add-on that changes the picture, as DLSS5 does, gets a tile in the menu next to the effects. It starts off in every preset: click its dot to turn it on, and the tile for its settings. Each preset keeps both, so a preset you share looks the same for anyone with the add-on.

Depth's settings are saved for your PC, not in the preset.

### Depth on a second graphics card

On Windows, a PC with two graphics cards, such as a laptop with one built into the processor and a dedicated one, can estimate depth on the card that isn't drawing the game, so the game's card has less to do. **Run the model on** under Depth's settings picks where:

- **Unishade's graphics card**, the default, keeps everything on one card.
- **Another graphics card when it keeps up** moves the model to the other card, and back to Unishade's when depth takes longer than **Longest wait for depth** to arrive there. It tries the other card again after half a minute, then after longer and longer waits.
- **Another graphics card** keeps the model there however slow it is.

Only the model moves. Shrinking the picture for it and turning its result into depth stay on Unishade's card, so only a few megabytes cross between the cards for each estimate. The depth effects themselves still run on Unishade's card.

This is experimental. It has only been checked on a PC with one graphics card standing in for two, so it's not yet known how much it speeds up a game.

**Other graphics card** picks which card the model moves to:

- **Automatic**, the default, takes a dedicated card besides Unishade's when there is one, the one with the most memory of its own, and otherwise the one built into the processor.
- **The one built into the processor** takes the card that shares the processor's memory. Depth tells it apart by how it reaches memory, not by how much it has. It costs the game least when Unishade's card is the busiest part of the PC, but it shares the processor's memory and power.
- **A dedicated one** takes a card with memory of its own besides Unishade's.
- **The one picked below** shows a list of the cards the model can move to. The pick is saved in `Depth graphics card.txt` in Unishade's data folder, by the card's model rather than by its place in the list, which can change when Windows starts. When the picked card is gone, the model stays on Unishade's card and Depth says why.

Depth from the other card arrives a little later, and effects show the last depth until the next arrives, as they always do while the model works. Depth goes back to Unishade's card and says why when the other card:

- **Stops working**, such as when its driver restarts. Depth tries it again later.
- **Takes longer than 5 seconds** for one estimate. Depth tries it again later.
- **Returns depth that can't be used** three times in a row, such as values that aren't numbers or nothing but zeros. Depth tries it again later.
- **Can't share memory or a fence with Unishade's card**, or lacks something else the model needs. Depth doesn't try it again until Unishade starts again.

### Model precision and how often Depth estimates

On Windows, Depth downloads its model twice, with half-precision weights and with full-precision ones. Both estimate the same depth, but which runs faster depends on the graphics card and its driver: some cards run the full-precision one nearly three times as fast. **Model precision** under Depth's settings picks which runs:

- **Automatic**, the default, times both the first time the model runs on a card, and again after its driver, the Detail setting or Depth's files change, and keeps the faster. That start takes a few seconds longer. An export that fails or returns depth that can't be used isn't picked. The choice is saved in `Depth model precision.txt` in Unishade's data folder; delete it to have Depth time them again.
- **Half** and **Full** always run that one. Without the full-precision file, such as after an update that didn't download it yet, Depth runs the half-precision one and the log says so.

The settings say which one the model runs with. Its file is twice the size, but the full-precision one took only about a fifth more of the graphics card's memory where it was measured, since most of that memory holds the model's work rather than its weights.

**Most estimates a second** keeps Depth from estimating more often than that, which leaves more of the graphics card to the game. The default is 10. On a GTX 1660 SUPER, that held a 60 fps game back about half as often as no limit did, for depth about 13 ms older. At 0, Depth estimates as often as the model can. A picture that stops changing isn't estimated again either way, and after a game or capture switch the first estimate comes at once.

On Windows, Depth checks every result on the graphics card before effects see it. A result that can't be used leaves depth as it was, and the log says so.

Depth never shows a result that was made for another game, capture or picture size. A result that arrives after one of those changed is dropped, and depth stays empty until the next one arrives.

Under the settings, Depth lists your graphics cards with their kind and how much of the memory Windows lets each use is in use, says which one the model runs on and why, how long depth takes from a frame to its result, how often it updates, and how old the depth shown is. It also counts results dropped as stale and the other card's failures, and shows the last problem. Macs choose where the model runs themselves, so the setting is Windows only.

On Windows, it also shows:

- **How far depth trails the picture**: how long ago the picture the depth was made from was last on screen, which is none once the picture stops changing.
- **How long Unishade's card spends** copying and shrinking the picture for the model, and turning a result into depth.
- **How long the worker waits** for the other card, and how long the copies there and back take, on cards that can time copies.

Every half minute, Unishade's log gets a line with these figures. When Depth stops, the log gets each figure since it started.

![Depth and DLSS5 settings](./images/addon-settings.png)

## Add-ons from other people

**Open folder** opens the Addons folder. Put an add-on's folder there and Unishade asks whether to load it, with the name, version and author the add-on gives. An add-on runs as part of Unishade, so only load ones you trust.

To write one, see [Unishade for developers](/developers/).
