using Bunit;
using Microsoft.AspNetCore.Components.Forms;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab.UI.Tests;

public sealed class SeriesLabTests : IAsyncDisposable
{
    private readonly BunitContext _context = new();
    private readonly LabState _lab;

    public SeriesLabTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
        _lab = _context.Services.GetRequiredService<LabState>();
        _lab.Change(_lab.Spec.WithProblem(ProblemKind.Forecast));
    }

    public ValueTask DisposeAsync() => _context.DisposeAsync();

    private static void Settle(IRenderedComponent<LabPage> page) => page.WaitForAssertion(() => Assert.True(page.Instance.IsUpToDate), TimeSpan.FromSeconds(10));

    private static void Act(IRenderedComponent<LabPage> page, Action action)
    {
        Settle(page);
        action();
        page.InvokeAsync(() => { }).GetAwaiter().GetResult();
        Settle(page);
    }

    [Fact]
    public void ForecastsTheExample()
    {
        var page = _context.Render<LabPage>();
        Settle(page);
        Assert.Contains("co2.csv", page.Markup);
        Assert.DoesNotContain("Next, ", page.Markup); // nothing to say until it has learnt something

        Act(page, () => { for (var i = 0; i < 20; i++) { _lab.Session.StepEpoch(); } });
        page.WaitForAssertion(() => Assert.Contains("Next, Dec 2026", page.Markup), TimeSpan.FromSeconds(5));
        Assert.Contains("Same change as 12 back", page.Markup);
        Assert.Equal(3, page.FindAll(".sc-plot path").Count(p => p.GetAttribute("d")!.Length > 0));

        page.FindAll(".sc-plot rect")[^1].TriggerEvent("onmouseenter", new Microsoft.AspNetCore.Components.Web.MouseEventArgs());
        page.WaitForAssertion(() => Assert.Contains("Forecast", page.Find(".lc-tip").TextContent));

        Act(page, () => page.FindAll("fluent-button").Single(b => b.TextContent.Trim() == "Use it").Click());
        Assert.StartsWith("next co2 = 4", page.Find(".ui-answer").TextContent.Trim());
        Assert.Equal(page.Find(".sc-next").TextContent, page.Find(".ui-answer").TextContent.Trim()["next co2 = ".Length..]);

        Act(page, () => page.Find("input[aria-label='How many earlier values to look at'], input[title='How many earlier values to look at']").Input("3"));
        Assert.Equal(3, page.FindAll(".nd-input").Count);
        Act(page, () => page.FindAll(".nl-check").Single(c => c.TextContent.Contains("Learn from the changes")).QuerySelector("input")!.Change(false));
        Assert.Contains("outside anything it learnt from", page.Markup);
    }

    [Fact]
    public void AFileCanBeChosenAndABadOneIsRefused()
    {
        var page = _context.Render<LabPage>();
        Settle(page);
        page.FindComponent<InputFile>().UploadFiles(InputFileContent.CreateFromText("day,sold\n1,2", "tiny.csv"));
        page.WaitForAssertion(() => Assert.Contains("at least 20", page.Find("[role=alert]").TextContent), TimeSpan.FromSeconds(5));
        Assert.Null(_lab.Spec.Series);

        var text = "day,sold,visitors\n" + string.Join("\n", Enumerable.Range(0, 80).Select(i => $"{new DateTime(2024, 1, 1).AddDays(i):yyyy-MM-dd},{100 + i % 7 * 10},{i % 4}"));
        page.FindComponent<InputFile>().UploadFiles(InputFileContent.CreateFromText(text, "shop.csv"));
        page.WaitForAssertion(() => Assert.Equal("shop.csv", _lab.Spec.Series?.Name), TimeSpan.FromSeconds(5));
        Settle(page);
        Assert.Contains("from 2024-01-01 to 2024-03-20", page.Markup);
        Act(page, () => page.Find("select[aria-label='Value to forecast']").Change("1"));
        Assert.Equal("visitors", _lab.Spec.Series!.Value);
        Act(page, () => page.FindAll("button").Single(b => b.TextContent.Trim() == "Carbon dioxide").Click());
        Assert.Contains("co2.csv", page.Markup);
    }

    [Fact]
    public void OtherColumnsCanBeUsed()
    {
        var page = _context.Render<LabPage>();
        Settle(page);
        Assert.Empty(page.FindAll(".se-others")); // the carbon dioxide has none
        Act(page, () => page.FindAll("button").Single(b => b.TextContent.Trim() == "Bike hire").Click());
        Assert.Equal(6, page.FindAll(".se-others select").Count);
        Assert.Equal(14, page.FindAll(".nd-input").Count); // 7 days, and 7 for the other columns
        Assert.NotEmpty(page.FindAll(".se-known"));
        // it needs the weather for the day after the end
        page.WaitForAssertion(() => Assert.Contains("it needs temp, humidity, wind, weather and holiday for 1 Jan 2013", page.Find(".sc-stops").TextContent));

        void Use(string column, string how)
        {
            var select = page.Find($"select[aria-label='How to use {column}']");
            Act(page, () => select.Change(select.QuerySelectorAll("option").Single(o => o.TextContent == how).GetAttribute("value")));
        }

        foreach (var column in new[] { "humidity", "wind", "weather", "holiday" })
        {
            Use(column, "Not used");
        }

        Use("temp", "Its past");
        Assert.Equal([new SeriesOther("temp", false)], _lab.Spec.Series!.Others!);
        Assert.Empty(page.FindAll(".se-known"));
        Act(page, () => page.Find("input[title='How many earlier values of the other columns to look at'], input[aria-label='How many earlier values of the other columns to look at']").Input("3"));
        Assert.Equal(10, page.FindAll(".nd-input").Count);

        Use("weather", "Known ahead");
        Act(page, () => { for (var i = 0; i < 3; i++) { _lab.Session.StepEpoch(); } });
        Act(page, () => page.FindAll("fluent-button").Single(b => b.TextContent.Trim() == "Use it").Click());
        var before = page.Find(".ui-answer").TextContent.Trim();
        Assert.StartsWith("next rentals = ", before);
        var weather = page.Find("select[aria-label='Value for weather next']");
        Assert.Equal(["clear", "mist", "rain or snow"], weather.QuerySelectorAll("option").Select(o => o.TextContent));
        Act(page, () => weather.Change("2"));
        Assert.NotEqual(before, page.Find(".ui-answer").TextContent.Trim());

        Act(page, () => page.FindAll("button").Single(b => b.TextContent.Trim() == "Carbon dioxide").Click());
        Assert.Null(_lab.Spec.Series);
    }
}
