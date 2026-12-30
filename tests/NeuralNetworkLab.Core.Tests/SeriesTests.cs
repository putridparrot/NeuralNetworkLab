using System.Globalization;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Export;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class SeriesTests
{
    private static string Rows(string heading, Func<int, string> row, int count = 60) => heading + "\n" + string.Join("\n", Enumerable.Range(0, count).Select(row));
    private static string Day(int i, string format) => new DateTime(2024, 1, 1).AddDays(i).ToString(format, CultureInfo.InvariantCulture);
    private static ExperimentSpec Spec(SeriesData? data) => (new ExperimentSpec().WithProblem(ProblemKind.Forecast) with { Series = data }).Normalised();

    [Theory]
    [InlineData("yyyy-MM-dd")]
    [InlineData("dd/MM/yyyy")]
    [InlineData("MM/dd/yyyy")]
    [InlineData("d.M.yy")]
    [InlineData("d MMM yyyy")]
    [InlineData("dd-MMM-yy")]
    [InlineData("MMM d, yyyy")]
    [InlineData("yyyy-MM-ddTHH:mm:ssZ")]
    [InlineData("dd/MM/yyyy HH:mm")]
    [InlineData("M/d/yyyy h:mm tt")]
    public void ReadsDatesHoweverTheyAreWritten(string format)
    {
        // newest first, as banks and share prices often are
        var data = SeriesData.Read("a.csv", Rows("when;sold", i => $"{Day(59 - i, format)};{59 - i}"));
        Assert.Equal(("when", "sold"), (data.When, data.Value));
        var problem = SeriesProblem.For(data, 0.3f);
        Assert.Equal(Enumerable.Range(0, 60).Select(i => (float)i), problem.Values);
        Assert.Equal(Day(0, format), problem.TimeOf(0));
        Assert.Equal("1 Mar 2024", problem.TimeOf(60)); // a leap year
    }

    [Theory]
    [InlineData("month", 1, "MMM yyyy", "Jan 2029")]
    [InlineData("month", 3, "yyyy-MM", "Jan 2039")]
    [InlineData("month", 12, "yyyy-MM-dd", "2084")]
    public void SaysWhenTheNextOnesAre(string heading, int months, string format, string next)
    {
        var problem = SeriesProblem.For(SeriesData.Read("a.csv", Rows($"{heading},v", i => $"{new DateTime(2024, 1, 1).AddMonths(i * months).ToString(format, CultureInfo.InvariantCulture)},{i % 5}")), 0.3f);
        Assert.Equal(next, problem.TimeOf(60));
    }

    [Fact]
    public void YearsRowsAndASingleColumnWorkToo()
    {
        var years = SeriesProblem.For(SeriesData.Read("a.csv", Rows("Year,rain", i => $"{1960 + i},{i % 7}")), 0.3f);
        Assert.Equal(("1960", "2020"), (years.TimeOf(0), years.TimeOf(60)));

        var alone = SeriesData.Read("a.csv", Rows("steps", i => $"{i * i % 11}"));
        Assert.Null(alone.When);
        Assert.Equal(("row 1", "row 61"), (SeriesProblem.For(alone, 0.3f).TimeOf(0), SeriesProblem.For(alone, 0.3f).TimeOf(60)));

        // something that only rises is what to forecast, not when it was
        Assert.Equal(("total", null), (SeriesData.Read("a.csv", Rows("total,shop", i => $"{i * 3 + 5},x")) is var r ? (r.Value, r.When) : default));
    }

    [Fact]
    public void LearnsFromThePastAndIsTestedOnWhatCameLater()
    {
        foreach (var changes in new[] { true, false })
        {
            var data = SeriesData.Example with { Changes = changes };
            var problem = SeriesProblem.For(data, 0.3f);
            Assert.True(problem.TrainPlaces.Max() < problem.TestPlaces.Min());
            Assert.Equal(631 - problem.Needed, problem.TrainPlaces.Count + problem.TestPlaces.Count);

            // spoiling the later values mustn't change anything it learns from, the scaling included
            var lines = data.Text.Split('\n');
            var from = problem.TestPlaces[0] + 1; // the headings are a line too
            var spoilt = SeriesProblem.For(data with { Text = string.Join('\n', lines.Select((l, i) => i < from || l.Length == 0 ? l : $"{l.Split(',')[0]},{9000 + i % 3}")) }, 0.3f);
            Assert.Equal((problem.Average, problem.Spread, problem.Repeat), (spoilt.Average, spoilt.Spread, spoilt.Repeat));
            Assert.All(problem.Build().Train.Zip(spoilt.Build().Train), p => { Assert.Equal(p.First.Inputs, p.Second.Inputs); Assert.Equal(p.First.Target, p.Second.Target); });
        }
    }

    [Fact]
    public void AnExampleIsAFewValuesAndTheNext()
    {
        var text = Rows("v", i => $"{i * i}");
        var values = SeriesProblem.For(SeriesData.Read("a.csv", text) with { Back = 3, Changes = false }, 0);
        var sample = values.Build().Train[0];
        Assert.Equal([0, 1, 4], sample.Inputs.Select(v => MathF.Round(v * values.Spread + values.Average)));
        Assert.Equal(9, values.Decode(sample.Target[0], [0, 1, 4]), 0.01f);

        var changes = SeriesProblem.For(SeriesData.Read("a.csv", text) with { Back = 3 }, 0);
        sample = changes.Build().Train[0];
        Assert.Equal([1, 3, 5], sample.Inputs.Select(v => MathF.Round(v * changes.Spread + changes.Average)));
        Assert.Equal(16, changes.Decode(sample.Target[0], [0, 1, 4, 9]), 0.01f);
    }

    [Fact]
    public void GapsAreSteppedOver()
    {
        var data = SeriesData.Read("a.csv", Rows("day,v", i => $"{(i == 7 ? "" : Day(i, "yyyy-MM-dd"))},{(i == 30 || i > 57 ? "NA" : (i % 7).ToString())}")) with { Back = 4 };
        var problem = SeriesProblem.For(data, 0.3f);
        Assert.Equal(1, problem.RowsWithoutTime);
        Assert.Equal(57, problem.Values.Count); // without the one that has no date, and the two at the end with no value
        Assert.All(problem.Build().Train.Concat(problem.Build().Test), s => Assert.All(s.Inputs.Append(s.Target[0]), v => Assert.True(float.IsFinite(v))));
        Assert.Throws<CsvException>(() => SeriesData.Read("a.csv", Rows("v,w", i => $"{(i % 2 == 0 ? i : "")},x")));
        Assert.Throws<CsvException>(() => SeriesData.Read("a.csv", Rows("v,w", i => $"{i},x", 15)));
        Assert.True(SeriesData.Read("a.csv", Rows("v", i => $"{i % 6}", 20)).Back < 12); // no room to look back so far
        Assert.Equal(20, SeriesProblem.For(SeriesData.Read("a.csv", Rows("day,v", i => $"{Day(i / 2, "yyyy-MM-dd")},{i}", 40)), 0.3f).SharedTimes);
    }

    [Fact]
    public void KeepsTheLatestOfALongFile()
    {
        var data = SeriesData.Read("long.csv", Rows("when,v", i => $"{Day(6999 - i, "dd/MM/yyyy")},{6999 - i}", 7000));
        var problem = SeriesProblem.For(data, 0.3f);
        Assert.Equal((7000, CsvTable.MaxRows), (data.RowsInFile, problem.Values.Count));
        Assert.Equal((2000f, 6999f), (problem.Values[0], problem.Values[^1]));
    }

    [Fact]
    public void ForecastsBetterThanSayingTheSameAgain()
    {
        SeriesReport Report(SeriesData data)
        {
            var spec = Spec(data);
            using var session = new TrainingSession(spec);
            session.TrainTo(50, CancellationToken.None);
            return SeriesReport.Make(session.Current, spec)!;
        }

        var report = Report(SeriesData.Example);
        Assert.InRange(report.TypicalError, 0.25, 0.4);
        Assert.InRange(report.LastTime, 1.15, 1.25);
        Assert.Equal((12, true), (report.Problem.Repeat, report.Problem.RepeatsChange));
        Assert.InRange(report.Repeating, 0.38, 0.42);
        Assert.Equal(24, report.Ahead.Count);
        Assert.InRange(report.Ahead[12], 429, 436); // about 2 to 3 more a year

        // the first forecast past the end is the same sum as any other
        Assert.Equal(report.Answers[^1].Place + 1, report.Problem.Values.Count);
        Assert.Equal("Dec 2026", report.Problem.TimeOf(report.Problem.Values.Count));

        var levels = Report(SeriesData.Example with { Changes = false });
        Assert.True(levels.TypicalError > 3, "it shouldn't manage to go past what it has seen");
        Assert.True(levels.Outside > 0.8);
    }

    [Fact]
    public void TheCodeForecastsToo()
    {
        foreach (var changes in new[] { true, false })
        {
            foreach (var hidden in new LayerSpec[][] { [], [new LayerSpec(4, ActivationKind.Tanh)] })
            {
                var spec = (Spec(SeriesData.Example with { Changes = changes, Back = 5 }) with { HiddenLayers = hidden }).Normalised();
                using var session = new TrainingSession(spec);
                session.TrainTo(10, CancellationToken.None);
                var network = session.Current.Network.Clone();
                var values = NetworkUse.Asks(spec).Select(a => a.Usual!.Value).ToArray();
                Assert.Equal(429.18f, values[^1]);
                var expected = SeriesReport.Make(session.Current, spec)!.Ahead[0];
                Assert.Equal(expected, spec.SeriesProblem!.Decode(network.Forward(NetworkUse.Inputs(spec, values))[0], values), 1e-3f);
                var predict = ExportTests.Compile(NetworkExport.CSharp("Next", spec, session.Data, network, 10));
                Assert.Equal(expected, (float)predict.Invoke(null, values.Cast<object>().ToArray())!, 2e-2f);
                Assert.Contains("inputsAreChanges", NetworkExport.Json(spec, session.Data, network, 10));
            }
        }
    }

    [Fact]
    public void IsSavedWithTheExperimentAndOnlyThen()
    {
        var spec = Spec(SeriesData.Read("mine.csv", Rows("secret,v", i => $"{Day(i, "yyyy-MM-dd")},{i % 9}")) with { Back = 5 });
        var opened = ExperimentSpec.FromJson(spec.ToJson());
        Assert.True(opened.IsSameAs(spec));
        Assert.Equal(5, opened.InputCount);
        Assert.DoesNotContain("secret", spec.WithProblem(ProblemKind.Csv).ToJson());
        Assert.True(spec.NeedsRestart(spec with { Series = spec.Series! with { Changes = false } }));
        Assert.False(spec.NeedsRestart(spec with { LearningRate = 1 }));
        Assert.Contains(spec.DifferencesFrom(spec with { Series = spec.Series! with { Back = 6 } }), d => d.StartsWith("Inputs"));
    }

    [Fact]
    public void MendsDataThatDoesntFit()
    {
        Assert.Equal("co2", Spec(SeriesData.Example with { Value = "gone" }).Series!.Value);
        Assert.Equal("month", Spec(SeriesData.Example with { When = "gone" }).Series!.When);
        Assert.Equal(SeriesData.MaxBack, Spec(SeriesData.Example with { Back = 500 }).Series!.Back);
        Assert.Null(Spec(SeriesData.Example with { Text = "rubbish" }).Series);
        Assert.Null(Spec(SeriesData.Example with { Text = null! }).Series);
    }
}
