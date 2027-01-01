using Bunit;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Drawing;
using NeuralNetworkLab.Language;
using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab.UI.Tests;

/// <summary>The map of words, and guessing the missing one.</summary>
public sealed class WordsPageTests : IAsyncLifetime
{
    private readonly BunitContext _context = new();

    public WordsPageTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
    }

    public Task InitializeAsync() => Task.CompletedTask;
    public async Task DisposeAsync() => await _context.DisposeAsync();

    private WordState Words => _context.Services.GetRequiredService<WordState>();

    [Fact]
    public async Task WugGoesWhereItsSentencesPutIt()
    {
        _context.Services.GetRequiredService<LabState>().StartLesson(LessonLibrary.Find("words"));
        var page = _context.Render<WordsPage>();
        Assert.Contains("Step 1 of 5", page.Markup);
        Assert.Contains("before any training", page.Markup);
        Assert.Equal(33, page.FindAll(".wm-word").Count);

        string[] Closest() => [.. page.FindAll(".wm-closest tbody tr").Select(r => r.Children[1].TextContent)];
        await Task.Run(() => Words.Session.Step(1500));
        page.WaitForAssertion(() => Assert.Contains("after 1,500 batches", page.Markup));
        Assert.All(Closest(), kind => Assert.Equal("animal", kind));

        await page.InvokeAsync(() => page.Find("select[aria-label^='What the sentences']").Change("2")); // a vehicle
        page.WaitForAssertion(() => Assert.Contains("before any training", page.Markup));
        Assert.Equal(WordKind.Vehicle, Words.Spec.MadeUp);
        await Task.Run(() => Words.Session.Step(1500));
        page.WaitForAssertion(() => Assert.All(Closest(), kind => Assert.Equal("vehicle", kind)));

        var was = Words.Session.Current.Network.Embeddings.Values;
        await page.InvokeAsync(() => page.FindAll("fluent-button").Single(b => b.TextContent == "Other start").Click());
        Assert.Equal(0, Words.Session.Current.Steps);
        Assert.NotEqual(was, Words.Session.Current.Network.Embeddings.Values);
    }

    [Fact]
    public async Task AnyWordCanBeHiddenOrLookedAt()
    {
        Words.Session.Step(1500);
        var page = _context.Render<WordsPage>();
        string[] Likeliest(int count) => [.. page.FindAll(".bars-name").Take(count).Select(n => n.TextContent).Order()];
        Assert.Equal(["juice", "milk", "tea", "water"], Likeliest(4));

        await page.InvokeAsync(() => page.Find("[title='Hide cat']").Click());
        Assert.All(Likeliest(6), w => Assert.Contains(WordSentences.Kind(w, WordKind.Animal), new[] { WordKind.Animal, WordKind.Person }));
        Assert.Empty(page.FindAll("[title='Hide the']"));

        await page.InvokeAsync(() => page.FindAll(".wm-word").Single(w => w.TextContent.Trim() == "car").Click());
        Assert.Equal("car", Words.Word);
        Assert.Equal("vehicle", page.Find(".wm-closest tbody tr").Children[1].TextContent);

        await page.InvokeAsync(() => page.Find(".wm-columns input[type=checkbox]").Change(true));
        Assert.Equal(49, page.FindAll(".wm-word").Count);

        string Sentences() => page.Find("[aria-label=Sentences]").TextContent;
        var before = Sentences();
        await page.InvokeAsync(() => page.FindAll(".nl-chip").Single(b => b.TextContent == "Other sentences").Click());
        Assert.NotEqual(before, Sentences());
        Assert.StartsWith("the cat drinks milk", Sentences().Trim());
        Assert.InRange(page.FindAll("[aria-label=Sentences] button").Count(b => b.TextContent.Contains("wug")), 2, 6);
    }

    [Fact]
    public void WordsNeverCoverEachOther()
    {
        var random = new Random(1);
        var labels = new WordLabels(600, 430);
        foreach (var spread in new[] { 200.0, 20, 3, 0 }) // the same words, drawing together
        {
            var dots = WordTrainingSession.Grouped.Select((w, i) => (w, 100 + i % 6 * 80 + spread * (random.NextDouble() - 0.5), 215 + spread * (random.NextDouble() - 0.5))).ToArray();
            var placed = labels.Arrange(dots);
            Assert.Equal(dots.Select(d => d.w), placed.Select(p => p.Word));
            Assert.All(placed, a => Assert.True(a.X >= 0 && a.X + a.Width <= 600 && a.Y is >= 7 and <= 423, $"{a.Word} is off the map"));
            Assert.All(placed, a => Assert.DoesNotContain(placed, b => a != b && a.X < b.X + b.Width && b.X < a.X + a.Width && Math.Abs(a.Y - b.Y) < 14));
        }
    }
}
