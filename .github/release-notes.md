A desktop app for seeing how neural networks work. Nothing else to install on most computers: .NET is included.

**New in this version**

- **Remember shapes:** a new page with a Hopfield network, which remembers small pictures. Damage one and watch it repair itself, or give it too many and see them blur together. The page explains how it works, with the sums for any square you point at. There's a lesson too: Filling in the gaps.
- **Networks stay trained:** Digits, Squeeze and redraw, Learn to play and Tiny GPT open as you left them. Press Reset to start afresh.
- **Saved experiments keep what was learnt:** open one in the Lab and it carries on from there. Experiments you saved before still open, with only their settings.
- **Learn to play stops when you press Pause:** the game used to keep moving, as if it were still learning. **Play without learning** lets you watch it when you want to.
- **Neurons that aren't in use:** Digits marks the ones that have stopped working, which look blank.
- **Fixed:** the Lab no longer tells you to add a hidden layer for a noisy straight line, which doesn't need one.

| Your computer | Download |
|---|---|
| Windows | `win-x64.zip` |
| Mac with an Apple chip (M1 or later) | `osx-arm64.zip` |
| Mac with an Intel chip | `osx-x64.zip` |
| Linux | `linux-x64.tar.gz` |

**It will warn you the first time.** The app isn't signed, because signing certificates cost money, so your computer says it doesn't know who made it. Only download it from this page.

- **Windows:** right-click the zip, choose Extract All, then open `NeuralNetworkLab.exe` in the new folder. If a blue box appears, choose **More info**, then **Run anyway**. On Windows 10 you may also need Microsoft's [WebView2 runtime](https://developer.microsoft.com/microsoft-edge/webview2/).
- **Mac:** open the zip, move the app to Applications and open it. When it's refused, go to **System Settings > Privacy & Security**, scroll down and choose **Open Anyway**. It needs macOS 14 or later.
- **Linux:** unpack it and run `NeuralNetworkLab/NeuralNetworkLab`. It needs Ubuntu 24.04, Debian 13 or something as recent (glibc 2.38), with WebKitGTK 4.1 and libnotify: `sudo apt install libwebkit2gtk-4.1-0 libnotify4`.

Each download was opened and used for a moment by an automatic check on its own kind of system before it was put here. `SHA256SUMS.txt` is for checking that yours arrived whole.
