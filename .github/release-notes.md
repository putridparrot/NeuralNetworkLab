A desktop app for seeing how neural networks work. Nothing else to install on most computers: .NET is included.

**New in this version**

- **Fool the digit reader:** a new view on the Digits page. Pick a digit, or draw one, and the app works out a small change that makes the network read it as another. Turn the change up and the network becomes sure of its wrong answer. A random change of the same size hardly ever fools it.
- **A new lesson:** Fooling a network, about how one can be sure and wrong. Concepts explains the idea.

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

Before it was put here, an automatic check on its own kind of system opened each download, trained a network, closed it, and opened it again to see that the network was still trained. `SHA256SUMS.txt` is for checking that yours arrived whole.
