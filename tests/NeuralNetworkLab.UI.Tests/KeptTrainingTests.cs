using Bunit;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Language;
using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Services;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.UI.Tests;

/// <summary>What was learnt is still there when the app is opened again.</summary>
public sealed class KeptTrainingTests : IDisposable
{
    private readonly string _folder = Path.Combine(Path.GetTempPath(), $"nnl-tests-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_folder))
        {
            Directory.Delete(_folder, recursive: true);
        }
    }

    /// <summary>The app, as if it had just been opened.</summary>
    private BunitContext Open()
    {
        var context = new BunitContext();
        context.JSInterop.Mode = JSRuntimeMode.Loose;
        context.Services.AddNeuralNetworkLabUI(_folder);
        return context;
    }

    private string FileOf(string page) => Path.Combine(_folder, "trained", $"{page}.json");

    private static float[] Weights(DenseNetwork network) => network.Parameters.SelectMany(p => p.Values).ToArray();

    [Fact]
    public async Task DigitsStayTrainedUntilReset()
    {
        float[] weights;
        await using (var app = Open())
        {
            var digits = app.Services.GetRequiredService<DigitsState>();
            digits.Change(digits.Spec with { Filters = 4 });
            app.Services.GetRequiredService<TrainingKeeper>().KeepAll();
            Assert.False(File.Exists(FileOf("digits"))); // nothing learnt yet
            digits.Session.StepEpoch();
            weights = Weights(digits.Session.Current.Network);
            app.Services.GetRequiredService<TrainingKeeper>().KeepAll();
        }

        await using (var app = Open())
        {
            var digits = app.Services.GetRequiredService<DigitsState>();
            var page = app.Render<DigitsPage>();
            page.WaitForAssertion(() => Assert.Contains("1 epoch, saved today", page.Markup));
            Assert.Equal((4, 1), (digits.Spec.Filters, digits.Session.Current.Epoch));
            Assert.Equal(weights, Weights(digits.Session.Current.Network));
            Assert.False(digits.IsRunning);

            var written = File.GetLastWriteTimeUtc(FileOf("digits"));
            app.Services.GetRequiredService<TrainingKeeper>().KeepAll();
            Assert.Equal(written, File.GetLastWriteTimeUtc(FileOf("digits"))); // only opening it doesn't save it again

            app.Services.GetRequiredService<LabState>().StartLesson(LessonLibrary.All.First(l => l.Page == "/digits"));
            var lesson = app.Render<DigitsPage>();
            lesson.WaitForAssertion(() => Assert.Contains("press Reset first", lesson.Markup));

            await Task.Run(digits.Session.StepEpoch);
            page.WaitForAssertion(() => Assert.DoesNotContain("Still trained", page.Markup));
            await page.InvokeAsync(digits.Reset);
            Assert.False(File.Exists(FileOf("digits")));
            Assert.Equal((4, 0), (digits.Spec.Filters, digits.Session.Current.Epoch));
        }

        await using (var app = Open())
        {
            Assert.Equal(0, app.Services.GetRequiredService<DigitsState>().Session.Current.Epoch);
        }
    }

    [Fact]
    public async Task SoDoTheOtherPages()
    {
        await using (var app = Open())
        {
            var (map, game, gpt) = (app.Services.GetRequiredService<DigitMapState>(), app.Services.GetRequiredService<GameState>(), app.Services.GetRequiredService<GptState>());
            map.Squeeze(8);
            map.Session.StepEpoch();
            game.Change(game.Spec with { Neurons = 8, Exploration = 0.5f });
            game.Session.StepGame();
            var drawing = app.Services.GetRequiredService<DiffusionState>();
            drawing.Change(drawing.Spec with { Neurons = 32 });
            drawing.Session.Step(2);
            var words = app.Services.GetRequiredService<WordState>();
            words.Change(new WordSpec(WordKind.Food, 4));
            words.Session.Step(3);
            gpt.Paste(string.Concat(Enumerable.Repeat("the owl and the pussycat went to sea ", 60)));
            gpt.Session!.Step();
            app.Services.GetRequiredService<TrainingKeeper>().KeepAll();
        }

        await using (var app = Open())
        {
            var (map, game, gpt) = (app.Services.GetRequiredService<DigitMapState>(), app.Services.GetRequiredService<GameState>(), app.Services.GetRequiredService<GptState>());
            var mapPage = app.Render<DigitMapPage>();
            mapPage.WaitForAssertion(() => Assert.Contains("1 epoch, saved today", mapPage.Markup));
            Assert.Equal((8, 1), (map.Numbers, map.Session.Current.Epoch));
            Assert.Contains("2 batches, saved today", app.Render<DiffusionPage>().Markup);
            Assert.Equal(32, app.Services.GetRequiredService<DiffusionState>().Spec.Neurons);
            Assert.Contains("3 batches, saved today", app.Render<WordsPage>().Markup);
            Assert.Equal(new WordSpec(WordKind.Food, 4), app.Services.GetRequiredService<WordState>().Spec);
            Assert.Contains("1 game, saved today", app.Render<PlayPage>().Markup);
            Assert.Equal((8, 0.5f, 1), (game.Spec.Neurons, game.Spec.Exploration, game.Session.Current.Games));
            Assert.Contains("1 step, saved today", app.Render<GptPage>().Markup);
            Assert.StartsWith("the owl", gpt.Text);

            gpt.ChooseText("rhymes");
            Assert.False(File.Exists(FileOf("gpt"))); // and the pasted text with it
            Assert.Null(gpt.Opened);
        }
    }

    [Fact]
    public async Task ADamagedFileIsAsGoodAsNone()
    {
        Directory.CreateDirectory(Path.Combine(_folder, "trained"));
        File.WriteAllText(FileOf("digits"), "{\"Spec\":{\"HiddenLayers\":null,\"Features\":null},\"Run\":{\"Steps\":3}}");
        File.WriteAllText(FileOf("digits-map"), "not even JSON");
        File.WriteAllText(FileOf("play"), "{\"Spec\":{\"Neurons\":-4},\"Run\":{\"Steps\":3}}");
        File.WriteAllText(FileOf("digits-noise"), "{\"Spec\":{\"Neurons\":0},\"Run\":{\"Steps\":3}}");
        File.WriteAllText(FileOf("words"), "{\"Spec\":{\"MadeUp\":0,\"Seed\":9},\"Run\":{\"Steps\":3}}");
        File.WriteAllText(FileOf("gpt"), "{\"Spec\":{\"Shape\":{\"Heads\":0}},\"TextId\":\"chat\",\"Learnt\":{\"Run\":{}}}");
        await using var app = Open();
        Assert.Equal(24, app.Services.GetRequiredService<DigitsState>().Session.Current.Network.Layers[0].NeuronCount);
        Assert.Equal(0, app.Services.GetRequiredService<DigitMapState>().Session.Current.Epoch);
        Assert.Equal((128, 0), (app.Services.GetRequiredService<DiffusionState>().Spec.Neurons, app.Services.GetRequiredService<DiffusionState>().Session.Current.Steps));
        Assert.Equal((new WordSpec(), 0), (app.Services.GetRequiredService<WordState>().Spec, app.Services.GetRequiredService<WordState>().Session.Current.Steps));
        Assert.Equal(24, app.Services.GetRequiredService<GameState>().Spec.Neurons);
        Assert.Equal(0, app.Services.GetRequiredService<GptState>().Session!.Current.Steps);
        Assert.DoesNotContain("Still trained", app.Render<GptPage>().Markup);
    }

    [Fact]
    public async Task ASavedExperimentCarriesOn()
    {
        float[] weights;
        await using (var app = Open())
        {
            var lab = app.Services.GetRequiredService<LabState>();
            var page = app.Render<LabPage>();
            await page.InvokeAsync(() => page.FindAll("fluent-button").Single(b => b.TextContent == "Save or open").Click());
            await page.InvokeAsync(() => page.Find(".lab-name").Input("fresh"));
            await page.InvokeAsync(() => page.FindAll("fluent-button").Single(b => b.TextContent == "Save").Click());
            Assert.Contains("Saved fresh, with only its settings.", page.Markup);

            for (var i = 0; i < 3; i++)
            {
                lab.Session.StepEpoch();
            }

            weights = Weights(lab.Session.Current.Network);
            await page.InvokeAsync(() => page.Find(".lab-name").Input("trained"));
            await page.InvokeAsync(() => page.FindAll("fluent-button").Single(b => b.TextContent == "Save").Click());
            Assert.Contains("Saved trained, 3 epochs into its training.", page.Markup);
        }

        await using (var app = Open())
        {
            var lab = app.Services.GetRequiredService<LabState>();
            var library = app.Services.GetRequiredService<ExperimentLibrary>();
            var page = app.Render<LabPage>();
            await page.InvokeAsync(() => page.FindAll("fluent-button").Single(b => b.TextContent == "Save or open").Click());
            async Task OpenIt(string name) => await page.InvokeAsync(() => page.FindAll(".nl-chip").Single(b => b.TextContent == name).Click());

            await OpenIt("trained");
            Assert.Contains("Opened trained, 3 epochs into its training.", page.Markup);
            Assert.Equal(weights, Weights(lab.Session.Current.Network));
            Assert.Equal((3, false), (lab.Session.Current.Epoch, lab.Session.IsRunning));
            Assert.Equal(lab.Spec.ToJson(), library.Load("trained").Spec!.ToJson()); // still an ordinary experiment to Compare

            // the settings changed in the file, so what was learnt no longer fits
            var file = Path.Combine(library.Folder, "trained.json");
            var other = lab.Spec with { HiddenLayers = [new LayerSpec(3, Activations.ActivationKind.Tanh)] };
            Assert.Null(library.Save("trained", other, library.LoadTrained("trained")));
            await OpenIt("trained");
            Assert.Contains("be read.", page.Markup);
            Assert.Equal((3, 0), (lab.Spec.HiddenLayers[0].Neurons, lab.Session.Current.Epoch));
            Assert.True(File.Exists(file));

            await OpenIt("fresh");
            Assert.Contains("Opened fresh. Only its settings were saved.", page.Markup);
        }
    }

    [Fact]
    public void ItSaysWhenItCannotSave()
    {
        Directory.CreateDirectory(_folder);
        File.WriteAllText(Path.Combine(_folder, "trained"), "a file where the folder should be");
        var store = new TrainingStore(Path.Combine(_folder, "trained"));
        Assert.False(store.Save("play", "anything"));
        Assert.Contains("couldn't be saved", store.Error);
    }
}
