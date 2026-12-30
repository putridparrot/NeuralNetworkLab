using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class SweepTests
{
    private static readonly string[] Names = ["A", "B", "C"];

    private static IEnumerable<SweepRun> Runs(int value, params double[] right) =>
        right.Select((r, seed) => new SweepRun(value, seed, r, 1 - r, false, [(0, 1), (1, 1 - r)]));

    [Fact]
    public void ABigSteadyGapIsAWin()
    {
        var report = SweepReport.From(2, [.. Runs(0, 0.70, 0.72, 0.71, 0.69, 0.70), .. Runs(1, 0.95, 0.96, 0.94, 0.95, 0.97)], false);
        Assert.Equal((1, 0), (report.Best, report.TooClose.Count));
        Assert.Contains("B did best", report.Verdict(Names));
        Assert.Equal(0.704, report.Rows[0].Average!.Value, 6);
    }

    [Fact]
    public void AGapThatDependsOnTheSeedIsTooCloseToCall()
    {
        SweepRun[] runs = [.. Runs(0, 0.95, 0.70, 0.96, 0.75, 0.94), .. Runs(1, 0.80, 0.97, 0.85, 0.96, 0.90)];
        var report = SweepReport.From(2, runs, false);
        Assert.Equal(1, report.Best);
        Assert.Equal([0], report.TooClose);
        Assert.Contains("No clear winner", report.Verdict(Names));
        var three = SweepReport.From(3, [.. runs, .. Runs(2, 0.5, 0.5, 0.5, 0.5, 0.5)], false);
        Assert.Contains("A is too close to call. The rest did worse.", three.Verdict(Names));
    }

    [Fact]
    public void TheThresholdIsStudentsT()
    {
        // 5 seeds need t over 2.776. These gaps give 4.24, 1.73 and none at all
        static SweepReport With(params double[] gaps) => SweepReport.From(2, [.. Runs(0, new double[5]), .. Runs(1, gaps)], false);
        Assert.Empty(With(1, 2, 3, 4, 5).TooClose);
        Assert.Equal([0], With(-1, 2, 3, 0, 4).TooClose);
        Assert.Equal([1], With(0, 0, 0, 0, 0).TooClose); // a dead heat: the first is as good as any
    }

    [Fact]
    public void ADeadHeatIsNotAWinForTheFirst()
    {
        var level = SweepReport.From(3, [.. Runs(0, 1, 1, 1), .. Runs(1, 1, 1, 1), .. Runs(2, 0.5, 0.5, 0.5)], false);
        Assert.Equal("A and B share the best average. The rest did worse.", level.Verdict(Names));
    }

    [Fact]
    public void AValueThatBlowsUpCannotWin()
    {
        SweepRun[] runs = [.. Runs(0, 0.8, 0.8, 0.81), .. Runs(1, 0.99, 0.99), new SweepRun(1, 2, 0.5, double.NaN, true, [])];
        foreach (var byLoss in new[] { false, true })
        {
            var report = SweepReport.From(2, runs, byLoss);
            Assert.Equal((0, 1), (report.Best, report.Rows[1].BlewUp));
            Assert.Contains("B blew up at least once", report.Verdict(Names));
        }

        Assert.Equal(2, SweepReport.Curve(1, runs).Count);
        Assert.Contains("Every value blew up", SweepReport.From(1, [.. Enumerable.Range(0, 3).Select(s => new SweepRun(0, s, 0, double.NaN, true, []))], false).Verdict(Names));
        Assert.Contains("enough runs", SweepReport.From(2, [.. Runs(0, 1, 1)], false).Verdict(Names));
    }

    [Fact]
    public async Task EveryRunIsTheOneTheLabWouldGive()
    {
        var spec = new ExperimentSpec();
        var values = SweepSettings.Values(SweepKind.LearningRate, spec, false).Where(v => v.Name is "0.01" or "0.1").ToArray();
        using var sweep = new Sweep(SweepKind.LearningRate, values, 3, 15);
        await sweep.Start();
        Assert.False(sweep.IsRunning);
        Assert.Null(sweep.Error);
        Assert.Equal(6, sweep.Runs.Select(r => (r.Value, r.Seed)).Distinct().Count());
        foreach (var run in sweep.Runs)
        {
            var alone = TrainingTests.Train(values[run.Value].Spec with { Seed = spec.Seed + run.Seed }, 15);
            Assert.Equal((alone.TestLoss, alone.TestAccuracy), (run.Loss, run.Right));
            Assert.Equal(16, run.Curve.Count);
        }
    }

    [Fact]
    public async Task ItCanBeStopped()
    {
        using var sweep = new Sweep(SweepKind.LearningRate, SweepSettings.Values(SweepKind.LearningRate, new ExperimentSpec(), false), 20, 1_000_000);
        var work = sweep.Start();
        Assert.True(sweep.IsRunning);
        sweep.Stop();
        await work.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.False(sweep.IsRunning);
        Assert.Empty(sweep.Runs);
    }

    [Theory]
    [InlineData(ProblemKind.Circles)]
    [InlineData(ProblemKind.Sine)]
    [InlineData(ProblemKind.GateXor)]
    [InlineData(ProblemKind.Table)]
    [InlineData(ProblemKind.Csv)]
    [InlineData(ProblemKind.Forecast)]
    public async Task EverySettingOnOfferCanBeSwept(ProblemKind problem)
    {
        var spec = new ExperimentSpec().WithProblem(problem) with { LearningRate = 0.02f };
        foreach (var kind in SweepSettings.Kinds(spec, false))
        {
            var values = SweepSettings.Values(kind, spec, false);
            Assert.Equal(values.Count, values.Select(v => v.Name).Distinct().Count());
            Assert.Equal(values.Count, values.Select(v => v.Spec.Normalised().ToJson()).Distinct().Count());
            using var sweep = new Sweep(kind, values, 1, 2);
            await sweep.Start();
            Assert.Null(sweep.Error);
            Assert.Equal(values.Count, sweep.Runs.Count);
            Assert.Equal(problem is not (ProblemKind.Sine or ProblemKind.Forecast), sweep.IsClassification);
        }
    }
}
