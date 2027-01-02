A desktop app for seeing how neural networks work. Nothing else to install on most computers: .NET is included.

**New in this version**

- **Words:** a new page where you can watch words turn into numbers. Each gets two, so it has a place on a map. As the network learns to guess missing words, the animals, foods, vehicles and others gather into groups, though nobody told it there were any.
- **A made-up word, wug:** choose what the sentences use it as, and see where it ends up.
- **A new lesson:** Words as numbers, about how a network can tell which words are alike. It comes just before the Tiny GPT one, because language models begin this way too.

| Your computer | Download |
|---|---|
| Windows | `win-x64.zip` |
| Mac with an Apple chip (M1 or later) | `osx-arm64.zip` |
| Mac with an Intel chip | `osx-x64.zip` |
| Linux | `linux-x64.tar.gz` |

**Opening it the first time.** The Mac app is signed and checked by Apple. The Windows one is currently not signed, so Windows says it doesn't know who made it. Only download it from this page.

- **Windows:** right-click the zip, choose Extract All, then open `NeuralNetworkLab.exe` in the new folder. If a blue box appears, choose **More info**, then **Run anyway**. On Windows 10 you may also need Microsoft's [WebView2 runtime](https://developer.microsoft.com/microsoft-edge/webview2/).
- **Mac:** open the zip, move the app to Applications and open it. If it asks whether you're sure, because it came from the internet, choose **Open**. It needs macOS 14 or later.
- **Linux:** unpack it and run `NeuralNetworkLab/NeuralNetworkLab`. It needs Ubuntu 24.04, Debian 13 or something as recent (glibc 2.38), with WebKitGTK 4.1 and libnotify: `sudo apt install libwebkit2gtk-4.1-0 libnotify4`.

Before it was put here, an automatic check on its own kind of system opened each download, trained a network, closed it, and opened it again to see that the network was still trained. `SHA256SUMS.txt` is for checking that yours arrived whole.
