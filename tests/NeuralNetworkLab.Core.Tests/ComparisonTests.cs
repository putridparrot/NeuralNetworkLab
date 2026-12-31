using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class ComparisonTests
{
    private static readonly ExperimentSpec Usual = new();

    private static string[] Different(Comparison c) => c.Settings.Where(s => !s.IsSame).Select(s => s.Name).ToArray();

    [Fact]
    public void ShowsWhatDiffersAndGivesBothTheSameSeed()
    {
        var c = Comparison.Of(Usual with { Seed = 7 }, Usual with { LearningRate = 0.1f, HiddenLayers = [new LayerSpec(3, ActivationKind.ReLU)] });
        Assert.Equal(["Hidden layers", "Learning rate"], Different(c));
        Assert.Equal((7, 7), (c.First.Seed, c.Second.Seed));
        Assert.Equal((null, null, Score.Right, true), (c.WhyNot, c.Warning, c.Score, c.SameLoss));
    }

    [Fact]
    public void NothingToCompare()
    {
        Assert.Contains("same settings", Comparison.Of(Usual, Usual).WhyNot);
        Assert.Contains("Only the seed", Comparison.Of(Usual, Usual with { Seed = 2 }).WhyNot);
        // a gate has no noise, so setting it changes nothing
        var gate = Usual.WithProblem(ProblemKind.GateXor);
        Assert.Contains("same settings", Comparison.Of(gate, gate with { Noise = 0.3f }).WhyNot);
    }

    [Fact]
    public void DifferentQuestionsAreNotScored()
    {
        Assert.Contains("different problems", Comparison.Of(Usual, Usual.WithProblem(ProblemKind.Xor)).WhyNot);
        Assert.Contains("different problems", Comparison.Of(Usual, Usual.WithProblem(ProblemKind.Forecast)).WhyNot);
        Assert.Contains("different problems", Comparison.Of(Usual.WithProblem(ProblemKind.Forecast), Usual).WhyNot);
        var blobs = Usual.WithProblem(ProblemKind.Blobs);
        Assert.Contains("numbers of classes", Comparison.Of(blobs, (blobs with { Classes = 3 }).Normalised()).WhyNot);
        Assert.Null(Comparison.Of(Usual, Usual with { Classes = 3, L2 = 0.1f }).WhyNot); // a ring only ever has two
        Assert.Contains("holds examples back", Comparison.Of(Usual, Usual with { TestShare = 0 }).WhyNot);

        var table = Usual.WithProblem(ProblemKind.Table);
        Assert.Contains("different tables", Comparison.Of(table, table with { Table = table.Table.WithCell(0, 0, 1) }).WhyNot);
        Assert.Contains("same settings", Comparison.Of(table, ExperimentSpec.FromJson(table.ToJson())).WhyNot);

        var csv = Usual.WithProblem(ProblemKind.Csv);
        var mass = csv.WithCsv(CsvData.Example.WithAnswer(CsvData.Example.Table.Column("body_mass_g")!));
        Assert.Contains("different answers", Comparison.Of(csv, mass).WhyNot);
        var other = csv.WithCsv(CsvData.Read("penguins.csv", CsvData.Example.Text.Replace("Adelie", "Emperor")));
        Assert.Contains("different files", Comparison.Of(csv, other).WhyNot);
    }

    [Fact]
    public void WarnsWhenTheExamplesDiffer()
    {
        var c = Comparison.Of(Usual, Usual with { Noise = 0.2f, DataSeed = 2, LearningRate = 0.1f });
        Assert.Null(c.WhyNot);
        Assert.Contains("difference in noise and data seed.", c.Warning);
    }

    [Fact]
    public void LossesAreComparedOnlyWhenTheyMeasureTheSameThing()
    {
        var squared = Comparison.Of(Usual, Usual with { Loss = LossKind.MeanSquaredError });
        Assert.Equal((null, Score.Right, false), (squared.WhyNot, squared.Score, squared.SameLoss));

        // learning the changes scales the answer differently, but the miss is in the same units
        var forecast = Usual.WithProblem(ProblemKind.Forecast);
        var values = Comparison.Of(forecast, forecast with { Series = SeriesData.Example with { Changes = false } });
        Assert.Equal((null, Score.Miss, false), (values.WhyNot, values.Score, values.SameLoss));
        var further = Comparison.Of(forecast, forecast with { Series = SeriesData.Example with { Back = 3 } });
        Assert.Equal((null, true), (further.WhyNot, further.SameLoss));

        var curve = Usual.WithProblem(ProblemKind.Sine);
        Assert.Equal((Score.Loss, true), (Comparison.Of(curve, curve with { L2 = 0.1f }).Score, Comparison.Of(curve, curve with { L2 = 0.1f }).SameLoss));
    }

    [Fact]
    public async Task ForecastsAreJudgedInTheirOwnUnits()
    {
        var forecast = Usual.WithProblem(ProblemKind.Forecast);
        var c = Comparison.Of(forecast, forecast with { Series = SeriesData.Example with { Changes = false } });
        using var sweep = new Sweep(null, [new SweepValue("changes", c.First), new SweepValue("values", c.Second)], 3, 10);
        await sweep.Start();
        Assert.Null(sweep.Error);
        var report = SweepReport.From(2, sweep.Runs, c.Score);
        Assert.Equal(0, report.Best);
        Assert.InRange(report.Rows[0].Average!.Value, 0.2, 0.8); // parts per million
        Assert.True(report.Rows[1].Average > 3);
        Assert.Contains("changes did best", report.Verdict(["changes", "values"], "experiment"));
        Assert.Equal([0, 1], sweep.Runs.Where(r => r.End is not null).Select(r => r.Value).Order());
        Assert.All(sweep.Runs, r => Assert.Equal(r.Seed == 0, r.End is not null));
    }
}
