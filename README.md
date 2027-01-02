# Neural Network Lab

A desktop app for seeing how neural networks work. Change the inputs, outputs, hidden layers, activation functions and training settings, and watch what each one does while the network learns.

It's written in C#: Blazor and Fluent UI in a native window ([Photino](https://www.tryphotino.io/)), for Windows, macOS and Linux. The networks are written from scratch too, with no machine learning library, so the code is there to read.

**[Website, guide and tutorial](https://putridparrot.github.io/NeuralNetworkLab/)** · **[Download](https://putridparrot.github.io/NeuralNetworkLab/#download)**

## What's in it

- **Lab**: sort points into groups, fit curves, learn the classic logic gates (NOT, AND, OR, NAND, NOR, XOR and XNOR), a table you type in, or a CSV file of your own. Forecast what comes next from past values, with help from other columns such as the weather or a price, and with a memory that reads the values one at a time (a recurrent network) if you like. See every neuron's response, change weights by hand, let signals skip past layers (as in a residual network), compare runs, and get told in plain words when training goes wrong.
- **Use it**: ask a trained network about new values, see the sum, and take it away as a C# class or JSON.
- **Step through**: one round of learning with the real numbers: forward, loss, backward, update.
- **Sweep**: try several values of one setting, a few times each, and find out which is really better and which was lucky.
- **Compare**: put two saved experiments side by side. See which settings differ, what each network learnt and whether one really is better.
- **Digits**: train on real handwriting, then draw your own. If it gets one wrong, tell it what you drew and it learns from that too. Turn on filters to make it a convolutional network, and see what each filter finds in your drawing. See which neurons responded, and what pushed each digit's score up or down. Or have it squeeze each digit into two numbers and redraw it (an autoencoder), and explore the map it makes.
- **Fool the digit reader**: find a small change to a picture that makes the network read it as another digit, and see that a random change of the same size hardly ever does.
- **Learn to play**: a network learns a small game from nothing but whether it won (reinforcement learning). See what it expects from each move.
- **Draw from noise**: a small diffusion model, the idea behind image generators. It learns to see handwritten digits through noise, then draws new ones out of nothing but noise.
- **Remember shapes**: a Hopfield network remembers small pictures. Damage one and watch it repair itself, or give it too many and see them blur together.
- **Words**: watch words turn into numbers. Each gets two, and as the network learns to guess missing words, those used alike gather on a map. A made-up word finds its place too.
- **Tiny GPT**: a very small version of the kind of model behind ChatGPT. Train it on a page of text, chat to it, and see what it pays attention to. It copies the style of its text; it can't hold a real conversation.
- **Lessons**: short experiments that each answer one question, such as why hidden layers matter.
- **Concepts**: every term explained, with graphs of the activation functions to try values on. The same text is behind the **?** beside each option.

Every problem and page has an **About** button: where the data comes from, what the network is doing and what to expect.

## Run it

To just use it, [download it](https://putridparrot.github.io/NeuralNetworkLab/#download). To run it from the source code:

You need the [.NET SDK](https://dotnet.microsoft.com/download), version 10 or later.

```
dotnet run --project src/NeuralNetworkLab.Desktop -c Release
```

Use Release: training is noticeably slower in Debug. Windows needs the WebView2 runtime (part of Windows 11, and usually already on Windows 10). Linux needs WebKitGTK 4.1 and libnotify, on Ubuntu 24.04, Debian 13 or something as recent.

To make a copy that runs without the SDK, for example for an Apple silicon Mac:

```
dotnet publish src/NeuralNetworkLab.Desktop -c Release -r osx-arm64 --self-contained -o publish/osx-arm64
```

Use `osx-x64`, `win-x64` or `linux-x64` for the others.

To make a release: set `Version` in the Desktop project and in the download links in `website/index.html`, say what's new in `.github/release-notes.md`, merge it, then push a tag to match, such as `v0.1.0`. GitHub makes a download for each system, opens each one to check it works, and puts them in a draft release for you to publish. Publishing it puts the website online with the new links. `tools/package.sh` makes one by hand.

The Mac downloads are signed and checked by Apple (notarized), so Macs open them without refusing. That needs an Apple Developer membership and these repository secrets, without which making a release stops with an error:

| Secret | What |
|---|---|
| `MAC_CERTIFICATE` | The "Developer ID Application" certificate and its private key, exported from Keychain Access as a `.p12`, in base64 |
| `MAC_CERTIFICATE_PASSWORD` | The password chosen when exporting it |
| `NOTARY_KEY` | The text of an App Store Connect API key's `.p8` file (a team key, with the Developer role) |
| `NOTARY_KEY_ID`, `NOTARY_ISSUER` | That key's ID and issuer ID, shown beside it |

To try them without making a release, run the Downloads workflow by hand. Pull requests don't get the secrets, so the Mac downloads they make aren't signed by a developer.

Settings, saved experiments and trained networks are in `.neuralnetworklab` in your home folder.

## Find your way around the code

| Where | What |
|---|---|
| `src/NeuralNetworkLab.Core` | The networks, training, data, lessons and explanations. No UI. |
| `src/NeuralNetworkLab.UI` | The pages and controls, as a Razor class library. |
| `src/NeuralNetworkLab.Desktop` | The window. |
| `tests` | `dotnet test NeuralNetworkLab.slnx`. GitHub also runs them on Windows, macOS and Linux for every pull request. |
| `tools/preview` | The same UI in a browser, to check it. Also takes the screenshots (`--shots`) and makes the app's icon from its SVGs (`--icons`). |
| `website` | The website, user guide, [tutorial](website/tutorial.html), [concepts](website/concepts.html) and [short history](website/history.html): plain HTML and CSS, no build. GitHub Pages puts it online when it changes on `main`. The tests run the programs in `website/samples` and check the tutorial shows them, and their output, exactly. They also check the concepts page has the app's own words: after changing `Concept.cs`, run `ConceptsPageTests` with `UPDATE_WEBSITE=1` to rewrite it. |

To see how learning works, read these in order:

1. `Networks/Layer.cs`: what a layer does forwards, and how blame comes back through it.
2. `Networks/DenseNetwork.cs`: the layers together.
3. `Training/TrainingSession.cs`: `TrainBatch` is the whole of learning in one method.
4. `Networks/Recurrent.cs`: backpropagation through time.
5. `Games/GameTrainingSession.cs`: learning from rewards instead of right answers.
6. `Language/TinyGpt.cs` and `Language/Matrix.cs`: a transformer, including attention.

`GradientTests` checks all the calculus by nudging every weight and seeing how the loss really changes.

## Licence

The code is under the [MIT licence](LICENSE). The digits data has its own licence, below.

## Credits

Digits: *Optical Recognition of Handwritten Digits*, E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, [doi.org/10.24432/C50P49](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data files are unchanged.

Penguins: Horst AM, Hill AP, Gorman KB (2020), *palmerpenguins: Palmer Archipelago (Antarctica) penguin data*, [doi.org/10.5281/zenodo.3960218](https://doi.org/10.5281/zenodo.3960218). Collected by Kristen Gorman and the Palmer Station LTER; public domain (CC0). The file is unchanged.

Carbon dioxide: monthly averages at Mauna Loa, Dr. Xin Lan, NOAA Global Monitoring Laboratory, [gml.noaa.gov/ccgg/trends](https://gml.noaa.gov/ccgg/trends/), made freely available by NOAA. The app has the month and the average only, from May 1974.

Bike hire: *Bike Sharing*, H. Fanaee-T (2013), UCI Machine Learning Repository, [doi.org/10.24432/C5W894](https://doi.org/10.24432/C5W894), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Some columns are renamed or left out, and codes are words.

Tiny GPT's other texts are traditional nursery rhymes and the opening of *Alice's Adventures in Wonderland* by Lewis Carroll (1865), both in the public domain.

Neural Network Lab isn't affiliated with or endorsed by OpenAI. ChatGPT is OpenAI's product, mentioned only for comparison.
