A desktop app for seeing how neural networks work. Nothing else to install on most computers: .NET is included.

**New in this version**

- **Learn to play:** a new page where a network learns a small game, told only whether it won. It misses most of the time at first, and catches nearly every ball after about a thousand games.
- **Squeeze and redraw:** on the Digits page, a network squeezes each digit into two numbers and draws it again from those. Explore the map it makes, with similar digits grouped together though nobody told it which was which.
- **A memory for forecasts:** the network can read earlier values in order, one at a time, and shows how far back it learns from. It isn't always better: on the carbon dioxide example it does about as well as without, and it's slower to train.
- **Four new lessons:** Backpropagation, Squeeze and redraw, Reading in order, and Learning by trying. Concepts explains the ideas behind them.
- **Fixed:** Compare stopped with an error when the first experiment was a forecast and the second wasn't.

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
