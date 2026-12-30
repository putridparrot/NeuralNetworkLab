using System.Globalization;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Export;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

/// <summary>Forecasts that learn from other columns too.</summary>
public class SeriesOtherTests
{
    private static string Rows(string heading, Func<int, string> row, int count = 60) => heading + "\n" + string.Join("\n", Enumerable.Range(0, count).Select(row));
    private static string Day(int i) => new DateTime(2024, 1, 1).AddDays(i).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
    private static ExperimentSpec Spec(SeriesData? data) => (new ExperimentSpec().WithProblem(ProblemKind.Forecast) with { Series = data }).Normalised();

    // v is i², price is 10i and shop goes a, b, c, a...
    private static SeriesData Small(bool changes, params SeriesOther[] others) =>
        SeriesData.Read("a.csv", Rows("day,v,price,shop", i => $"{Day(i)},{i * i},{i * 10},{"abc"[i % 3]}")) with { Value = "v", Back = 2, Changes = changes, Others = others };

    [Fact]
    public void ThePastStopsShortAndWhatsKnownDoesNot()
    {
        var problem = SeriesProblem.For(Small(false, new("price", false), new("shop", true)) with { OthersBack = 2 }, 0);
        Assert.Equal(["Back 2", "Back 1", "price back 2", "price back 1", "shop: a next", "shop: b next", "shop: c next"], problem.Build().InputNames);
        Assert.Equal([9, 16, 30, 40, 2], problem.Given(5)); // to forecast 5²: the price up to 4, but the shop on the day
        var inputs = problem.Encode(problem.Given(5));
        Assert.Equal([0, 0, 1], inputs[^3..]);
        Assert.Equal(40, inputs[3] * problem.Others[0].Spread + problem.Others[0].Average, 0.01f);
    }

    [Fact]
    public void ChangesAreTakenOfTheOtherColumnsToo()
    {
        var problem = SeriesProblem.For(Small(true, new("price", false), new("shop", true)), 0);
        Assert.Equal([4, 9, 16, 30, 40, 1, 2], problem.Given(5));
        var inputs = problem.Encode(problem.Given(5));
        Assert.Equal(6, inputs.Length); // two changes in v, one in the price, and three for the shop
        Assert.Equal([0, -1, 1], inputs[^3..]); // from b to c
        Assert.Equal(10, inputs[2] * problem.Others[0].Spread + problem.Others[0].Average, 0.01f);
    }

    [Fact]
    public void NothingFromTheFutureGetsIn()
    {
        var data = SeriesData.Bikes with { Others = [new("temp", true), new("humidity", false), new("weather", false)], OthersBack = 2 };
        foreach (var changes in new[] { true, false })
        {
            var problem = SeriesProblem.For(data with { Changes = changes }, 0.3f);
            // spoil everything later than the last thing it learns from: the training examples and the scaling mustn't notice
            var lines = data.Text.TrimEnd().Split('\n');
            var from = problem.TrainPlaces[^1] + 2; // the headings are a line too
            string Spoil(string line) => string.Join(',', line.Split(',').Select((c, i) => i switch { 1 => "99999", 2 => "50", 3 => "70", 5 => "clear", _ => c }));
            var spoilt = SeriesProblem.For(data with { Changes = changes, Text = string.Join('\n', lines.Select((l, i) => i < from ? l : Spoil(l))) }, 0.3f);
            Assert.All(problem.Build().Train.Zip(spoilt.Build().Train), p => { Assert.Equal(p.First.Inputs, p.Second.Inputs); Assert.Equal(p.First.Target, p.Second.Target); });

            // spoil one day: only a column that's known ahead can change the forecast for that day
            var place = problem.TestPlaces[20];
            var oneDay = SeriesProblem.For(data with { Changes = changes, Text = string.Join('\n', lines.Select((l, i) => i == place + 1 ? Spoil(l) : l)) }, 0.3f);
            var differ = problem.Given(place).Zip(oneDay.Given(place)).Select((p, i) => (p, i)).Where(x => x.p.First != x.p.Second).Select(x => x.i).ToArray();
            Assert.Equal([problem.Needed + (changes ? 1 : 0)], differ); // the temperature of the day itself
        }
    }

    [Fact]
    public void ForecastsGoOnlyAsFarAsTheOtherColumns()
    {
        IReadOnlyList<float> Ahead(SeriesData data, out SeriesProblem problem)
        {
            var spec = Spec(data);
            using var session = new TrainingSession(spec);
            session.TrainTo(3, CancellationToken.None);
            problem = spec.SeriesProblem!;
            return SeriesReport.Make(session.Current, spec)!.Ahead;
        }

        // the last three days have a price but nothing sold yet
        var text = Rows("day,sold,price,rain", i => $"{Day(i)},{(i < 57 ? 20 + i % 7 : "")},{5 + i % 4},{(i < 57 ? i % 5 : "")}");
        var data = SeriesData.Read("a.csv", text) with { Value = "sold", Back = 7 };
        Assert.Equal(14, Ahead(data, out _).Count);
        Assert.Equal(3, Ahead(data with { Others = [new("price", true)] }, out var known).Count);
        Assert.Equal(Day(57), known.TimeOf(57));
        Assert.Equal("1 Mar 2024", known.TimeOf(60)); // past the end of the file
        Assert.Equal(["price"], known.RunOut(4).Select(o => o.Column.Name));
        Assert.Single(Ahead(data with { Others = [new("rain", false)] }, out _)); // yesterday's rain is known, today's isn't
        Assert.Empty(Ahead(data with { Others = [new("price", true), new("rain", true)] }, out var none));
        Assert.Equal(["rain"], none.RunOut(1).Select(o => o.Column.Name));
    }

    [Fact]
    public void TheCodeUsesTheOtherColumnsToo()
    {
        foreach (var changes in new[] { true, false })
        {
            foreach (var hidden in new LayerSpec[][] { [], [new LayerSpec(4, ActivationKind.Tanh)] })
            {
                var spec = (Spec(SeriesData.Bikes with { Changes = changes, Back = 3, OthersBack = 2, Others = [new("temp", true), new("wind", false), new("weather", true), new("holiday", false)] }) with { HiddenLayers = hidden }).Normalised();
                using var session = new TrainingSession(spec);
                session.TrainTo(5, CancellationToken.None);
                var network = session.Current.Network.Clone();
                var asks = NetworkUse.Asks(spec);
                Assert.Contains(asks, a => a.Name == "weather next" && a.Choices!.Count == 3);
                var predict = ExportTests.Compile(NetworkExport.CSharp("Next", spec, session.Data, network, 5));
                var problem = spec.SeriesProblem!;
                foreach (var place in problem.TestPlaces.Take(40))
                {
                    var given = problem.Given(place);
                    Assert.Equal(asks.Count, given.Length);
                    Assert.Equal(spec.InputCount, NetworkUse.Inputs(spec, given).Length);
                    var arguments = given.Zip(asks, (v, a) => a.Choices is null ? (object)v : a.Choices[(int)v]).ToArray();
                    var expected = problem.Forecast(network, place);
                    Assert.Equal(expected, (float)predict.Invoke(null, arguments)!, 1e-4f * (1 + MathF.Abs(expected)));
                }

                Assert.Contains("\"timesBack\": 0", NetworkExport.Json(spec, session.Data, network, 5));
            }
        }
    }

    [Fact]
    public void GapsLeaveOutTheExamplesThatNeedThem()
    {
        var data = SeriesData.Read("a.csv", Rows("day,v,w,rare", i => $"{Day(i)},{i % 7},{(i == 30 ? "" : i % 5)},{(i % 3 == 0 ? i % 4 : "")}")) with { Back = 2, Changes = false };
        var without = SeriesProblem.For(data, 0);
        Assert.Equal([30], without.TrainPlaces.Except(SeriesProblem.For(data with { Others = [new("w", true)] }, 0).TrainPlaces));
        Assert.Equal([31, 32], without.TrainPlaces.Except(SeriesProblem.For(data with { Others = [new("w", false)], OthersBack = 2 }, 0).TrainPlaces));
        Assert.True(data.CanUse(new SeriesOther("w", true)));
        Assert.False(data.CanUse(new SeriesOther("rare", true))); // never two in a row, which changes would need
        Assert.Null(data.Use(new SeriesOther("rare", true)).Others);
    }

    [Fact]
    public void MakesRoomAndMendsWhatDoesntFit()
    {
        var bikes = SeriesData.Bikes with { Back = 20, Others = null };
        Assert.Equal((17, 24), (bikes.Use(new SeriesOther("weekday", true)).Back, bikes.Use(new SeriesOther("weekday", true)).InputCount));
        Assert.DoesNotContain(bikes.OtherColumns, c => c.Name is "date" or "rentals");
        Assert.Equal(["temp", "weekday"], bikes.Use(new SeriesOther("weekday", true)).Use(new SeriesOther("temp", false)).Others!.Select(o => o.Column)); // the file's order
        Assert.False((bikes with { Others = [new("weekday", false)], OthersBack = 3 }).CanUse(new SeriesOther("weather", false)));

        // forecasting a column takes it off the list
        var temp = (SeriesData.Bikes with { Value = "temp" }).Fitted();
        Assert.Equal(["humidity", "wind", "weather", "holiday"], temp.Others!.Select(o => o.Column));

        var spec = Spec(SeriesData.Bikes with { OthersBack = 500, Others = [new("gone", true), new("date", true), new("temp", false), new("temp", true)] });
        Assert.Equal([new SeriesOther("temp", false)], spec.Series!.Others!);
        Assert.InRange(spec.InputCount, 2, SeriesData.MaxBack);
        Assert.Equal(spec.InputCount, DatasetBuilder.Build(spec).InputNames.Count);
        Assert.Null(Spec(SeriesData.Bikes with { Others = [] }).Series!.Others);
        var fits = SeriesData.Bikes;
        Assert.Same(fits, fits.Fitted()); // the same one, so what was worked out for it is kept
    }

    [Fact]
    public void IsSavedAndAnOlderFileStillOpens()
    {
        var spec = Spec(SeriesData.Bikes);
        Assert.True(ExperimentSpec.FromJson(spec.ToJson()).IsSameAs(spec));
        var less = spec with { Series = spec.Series!.Without("weather") };
        Assert.True(spec.NeedsRestart(less));
        Assert.Contains(less.DifferencesFrom(spec), d => d.StartsWith("Inputs") && d.Contains("weather known ahead"));

        var json = System.Text.Json.Nodes.JsonNode.Parse(Spec(SeriesData.Example with { Back = 5 }).ToJson())!;
        json["Series"]!.AsObject().Remove("Others");
        json["Series"]!.AsObject().Remove("OthersBack");
        var older = ExperimentSpec.FromJson(json.ToJsonString());
        Assert.Equal((5, null, 1), (older.Series!.Back, older.Series.Others, older.Series.OthersBack));
    }

    [Fact]
    public async Task TheWeatherHelpsToForecastBikes()
    {
        var with = Spec(SeriesData.Bikes);
        var alone = with with { Series = SeriesData.Bikes with { Others = null } };
        var comparison = Comparison.Of(alone, with);
        Assert.Equal((null, null, Score.Miss), (comparison.WhyNot, comparison.Warning, comparison.Score));
        using var sweep = new Sweep(null, [new SweepValue("alone", comparison.First), new SweepValue("with", comparison.Second)], 5, 50);
        await sweep.Start();
        Assert.Null(sweep.Error);
        var report = SweepReport.From(2, sweep.Runs, Score.Miss);
        Assert.Contains("with did best", report.Verdict(["alone", "with"]));
        Assert.True(report.Rows[1].Average < 0.95 * report.Rows[0].Average, $"{report.Rows[0].Average:0} alone, {report.Rows[1].Average:0} with");
    }

    [Fact]
    public void ComparingWarnsWhenGapsChangeTheTest()
    {
        var spec = Spec(SeriesData.Read("a.csv", Rows("day,v,w", i => $"{Day(i)},{i % 7},{(i % 6 == 0 ? "" : i % 5)}", 200)));
        Assert.Contains("gaps", Comparison.Of(spec, spec with { Series = spec.Series!.Use(new SeriesOther("w", true)) }).Warning);
    }
}
