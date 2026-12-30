using AngleSharp.Dom;
using Bunit;
using Microsoft.AspNetCore.Components.Forms;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab.UI.Tests;

public sealed class CsvLabTests : IAsyncLifetime
{
    private const string Houses = "price;rooms;town;ref\n";
    private readonly BunitContext _context = new();
    private readonly string _folder = Path.Combine(Path.GetTempPath(), "nnl-tests-" + Guid.NewGuid().ToString("N"));
    private readonly LabState _lab;

    public CsvLabTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(_folder);
        _lab = _context.Services.GetRequiredService<LabState>();
        _lab.Change(_lab.Spec.WithProblem(ProblemKind.Csv));
    }

    public Task InitializeAsync() => Task.CompletedTask;

    public async Task DisposeAsync()
    {
        await _context.DisposeAsync();
        if (Directory.Exists(_folder))
        {
            Directory.Delete(_folder, recursive: true);
        }
    }

    private static string HouseRows(int count = 40) => Houses + string.Join("\n", Enumerable.Range(0, count).Select(i => $"{100000 + 25000 * (i % 7) + (i % 2) * 40000};{i % 7};{(i % 2 == 0 ? "Leeds" : "York")};H-{i}"));

    private IRenderedComponent<LabPage> Open()
    {
        var page = _context.Render<LabPage>();
        Settle(page);
        return page;
    }

    private static void Settle(IRenderedComponent<LabPage> page) => page.WaitForAssertion(() => Assert.True(page.Instance.IsUpToDate), TimeSpan.FromSeconds(10));

    private static void Act(IRenderedComponent<LabPage> page, Action action)
    {
        Settle(page);
        action();
        page.InvokeAsync(() => { }).GetAwaiter().GetResult();
        Settle(page);
    }

    private static IElement Button(IRenderedComponent<LabPage> page, string text) => page.FindAll("fluent-button, button").Single(b => b.TextContent.Trim() == text);

    [Fact]
    public void StartsWithThePenguins()
    {
        var page = Open();
        Assert.Contains("penguins.csv", page.Markup);
        Assert.Equal(4, page.FindAll(".nd-input").Count);
        page.WaitForAssertion(() => Assert.Contains("Just guessing Adelie would get", page.Markup));
        Assert.Contains("island", page.FindAll(".cs-column").Select(c => c.TextContent));

        Act(page, () => page.FindAll(".cs-column").Single(c => c.TextContent == "island").Click());
        Assert.Equal(7, page.FindAll(".nd-input").Count);
    }

    [Fact]
    public void AFileCanBeChosenAndAskedAbout()
    {
        var page = Open();
        page.FindComponent<InputFile>().UploadFiles(InputFileContent.CreateFromText(HouseRows(), "houses.csv"));
        page.WaitForAssertion(() => Assert.Equal("houses.csv", _lab.Spec.Csv?.Name), TimeSpan.FromSeconds(5));
        Settle(page);
        Assert.Contains("ref: 40 different words", page.Markup);

        Act(page, () => page.Find("select[aria-label='Answer to learn']").Change("0"));
        Assert.Equal("price", _lab.Spec.Csv!.Answer);
        Act(page, () => { for (var i = 0; i < 200; i++) { _lab.Session.StepEpoch(); } });
        page.WaitForAssertion(() => Assert.Contains("typical error in price", page.Markup), TimeSpan.FromSeconds(5));
        Assert.Equal(_lab.Session.Data.Test.Count, page.FindAll(".cv-row").Count);

        Act(page, () => Button(page, "Use it").Click());
        Act(page, () => page.Find("input[aria-label='Value for rooms']").Input("3"));
        Act(page, () => page.Find("select[aria-label='Value for town']").Change("1"));
        var price = double.Parse(page.Find(".ui-answer").TextContent.Replace("price = ", ""), System.Globalization.CultureInfo.InvariantCulture);
        Assert.InRange(price, 200000, 230000); // 100,000 + 3 x 25,000 + 40,000 for York
        Assert.Contains("string town", page.Find(".ui-code").TextContent);
    }

    [Fact]
    public void CellsCanBePasted()
    {
        var page = Open();
        Act(page, () => Button(page, "Paste cells").Click());
        Act(page, () => page.Find("textarea").Input(HouseRows().Replace(';', '\t')));
        Button(page, "Use these cells").Click();
        page.WaitForAssertion(() => Assert.Equal("pasted cells", _lab.Spec.Csv?.Name), TimeSpan.FromSeconds(5));
        Settle(page);
        page.WaitForAssertion(() => Assert.Empty(page.FindAll("textarea")));
        Assert.Contains("copy of your data", OpenFiles(page));

        Act(page, () => Button(page, "Back to the penguins").Click());
        Assert.Contains("penguins.csv", page.Markup);
    }

    private static string OpenFiles(IRenderedComponent<LabPage> page)
    {
        Act(page, () => Button(page, "Save or open").Click());
        return page.Markup;
    }

    [Fact]
    public void AFileThatIsNoUseIsRefusedAndNothingElseChanges()
    {
        var page = Open();
        var before = _lab.Session;
        page.FindComponent<InputFile>().UploadFiles(InputFileContent.CreateFromText("a,b\n1,2", "tiny.csv"));
        page.WaitForAssertion(() => Assert.Contains("needs at least 10", page.Find("[role=alert]").TextContent), TimeSpan.FromSeconds(5));
        Assert.Same(before, _lab.Session);
    }
}
