A desktop app for seeing how neural networks work. Nothing else to install on most computers: .NET is included.

**New in this version**

- **Skip connections:** tick a box in the Lab and signals can go round a layer as well as through it. It's how today's very deep networks can be trained. The Lab now goes up to 8 hidden layers, so you can see a network that's stuck start to learn.
- **A new lesson:** Skipping past layers, about why adding layers can make a network worse, and what fixes it.
- **Activation graphs:** on the Concepts page, type a value and see where it lands on all seven activation functions, and whether the neuron counts as activated.
- **Back to defaults:** a button in the Lab that brings back the usual network and settings, which is handy after a lesson. Your problem and data stay.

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
