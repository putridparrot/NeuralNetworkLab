A desktop app for seeing how neural networks work. Nothing else to install on most computers: .NET is included.

**New in this version**

- **Filters on the Digits page:** turn the network into a convolutional one, the kind made for pictures. Draw a digit and see where each filter finds its pattern. It reads digits better, and copes better when they move.
- **A new lesson**, Seeing shapes, on why networks for pictures use filters.
- **Sweep** can try different numbers of filters, and Concepts explains filters and pooling.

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
