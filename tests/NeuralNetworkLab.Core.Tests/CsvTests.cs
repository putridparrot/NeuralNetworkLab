using System.Text;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Export;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class CsvTests
{
    private static string Rows(string heading, Func<int, string> row, int count = 20) => heading + "\n" + string.Join("\n", Enumerable.Range(0, count).Select(row));

    private static ExperimentSpec Spec(CsvData? data) => new ExperimentSpec().WithProblem(ProblemKind.Csv).WithCsv(data);

    [Fact]
    public void ReadsThePenguins()
    {
        var table = CsvData.Example.Table;
        Assert.Equal(344, table.Rows.Count);
        Assert.Equal(["Adelie", "Chinstrap", "Gentoo"], table.Column("species")!.Groups);
        Assert.Equal(CsvKind.Number, table.Column("body_mass_g")!.Kind);
        Assert.Equal(2, table.Column("body_mass_g")!.Numbers.Count(n => n is null)); // two are NA
    }

    [Theory]
    [InlineData(",", "1.5")]
    [InlineData(";", "1,5")] // as Excel saves it in much of Europe
    [InlineData("\t", "1.5")] // as cells are pasted
    [InlineData("\t", "1,5")]
    [InlineData("|", "1.5")]
    public void FindsTheSeparator(string separator, string number)
    {
        var table = CsvTable.Parse(Rows($"size{separator}kind", i => $"{(i == 0 ? number : i)}{separator}{(i % 2 == 0 ? "a" : "b")}"));
        Assert.Equal(["size", "kind"], table.Columns.Select(c => c.Name));
        Assert.Equal(1.5, table.Columns[0].Numbers[0]);
        Assert.Equal(["a", "b"], table.Columns[1].Groups);
    }

    [Fact]
    public void ReadsQuotesLineBreaksAndThousands()
    {
        var table = CsvTable.Parse("\uFEFF\"Price, each\",note\r\n" + string.Concat(Enumerable.Range(1, 12).Select(i => $"\"{i},234.5\",\"said \"\"{i % 2}\"\"\r\nthen left\"\r\n")));
        Assert.Equal("Price, each", table.Columns[0].Name);
        Assert.Equal(12, table.Rows.Count);
        Assert.Equal(1234.5, table.Columns[0].Numbers[0]);
        Assert.Equal("said \"1\"\r\nthen left", table.Rows[0][1]);
    }

    [Fact]
    public void TellsHeadingsFromData()
    {
        Assert.Equal("Column 1", CsvTable.Parse(string.Join("\n", Enumerable.Range(0, 12).Select(i => $"{i * i},a{i % 2}"))).Columns[0].Name);
        var years = CsvTable.Parse(Rows("place,2019,2020", i => $"p{i % 3},{i},{i * i}")); // the headings of two columns are numbers
        Assert.Equal(12, CsvTable.Parse(string.Join("\n", Enumerable.Range(0, 12).Select(i => $"{i * i},a{i % 2}"))).Rows.Count);
        Assert.Equal(["x", "x (2)", "Column 3"], CsvTable.Parse(Rows("x,x,", i => $"{i * i},{i % 3},{i % 4}")).Columns.Select(c => c.Name));
        Assert.Equal(3, years.Columns.Count);
    }

    [Fact]
    public void SaysWhyAColumnIsNoUse()
    {
        var text = Rows("id,name,same,blank,size", i => $"{i + 1},name {i},7,,{i * i}");
        var table = CsvTable.Parse(text);
        Assert.True(table.Column("id")!.CountsRows);
        Assert.Contains("different words", table.Column("name")!.WhyNot);
        Assert.Equal("the same in every row", table.Column("same")!.WhyNot);
        Assert.Equal("empty", table.Column("blank")!.WhyNot);
        var data = CsvData.Read("a.csv", text);
        Assert.Equal("size", data.Answer);
        Assert.Equal(["id"], data.Inputs); // only because there's nothing else
    }

    [Theory]
    [InlineData("")]
    [InlineData("just some words\nand more")]
    [InlineData("a,b\n1,2\n3,4")]
    [InlineData("PK\u0003\u0004\0\0")]
    public void SaysWhenAFileIsNoUse(string text) => Assert.Throws<CsvException>(() => CsvData.Read("a.csv", text));

    [Fact]
    public void DecodesWhatExcelSaves()
    {
        Assert.Equal("café", CsvTable.Decode(Encoding.Latin1.GetBytes("café")));
        Assert.Equal("café", CsvTable.Decode(Encoding.UTF8.GetBytes("café")));
        Assert.Equal("café", CsvTable.Decode([.. Encoding.Unicode.GetPreamble(), .. Encoding.Unicode.GetBytes("café")]));
    }

    [Fact]
    public void KeepsARandomPartOfALongFile()
    {
        var data = CsvData.Read("long.csv", Rows("x,y", i => $"{i},{i * 2.5}", 12000)); // sorted: the first 5,000 would stop at x = 4,999
        Assert.Equal(CsvTable.MaxRows, data.Table.Rows.Count);
        Assert.Equal(12000, data.RowsInFile);
        Assert.True(data.Table.Column("x")!.Numbers.Max() > 11900);
    }

    [Fact]
    public void LeavesOutRowsWithTooManyValues()
    {
        var data = CsvData.Read("a.csv", Rows("x,y", i => i == 3 ? "1,2,3" : i == 4 ? "5" : $"{i},{i * i}"));
        Assert.Equal(1, data.Table.BadRows);
        Assert.Equal(19, data.Table.Rows.Count);
        Assert.Null(data.Table.Column("y")!.Numbers[3]);
    }

    [Fact]
    public void ScalesFromTheTrainingRowsAlone()
    {
        var spec = Spec(CsvData.Example);
        var problem = spec.CsvProblem!;
        var data = DatasetBuilder.Build(spec);
        Assert.Equal(344, data.Train.Count + data.Test.Count);
        Assert.Empty(problem.TrainRows.Intersect(problem.TestRows));
        for (var i = 0; i < problem.Inputs.Count; i++)
        {
            var values = data.Train.Select(s => s.Inputs[i]).ToArray();
            Assert.Equal(0, values.Average(), 1e-3f);
            Assert.Equal(1, values.Average(v => v * v), 0.03f); // the gaps, filled with 0, take a little off
        }

        Assert.True(Math.Abs(data.Test.Average(s => s.Inputs[3])) > 1e-3); // the test rows' own average was not used
    }

    [Fact]
    public void WordsBecomeInputsAndGapsAreFilled()
    {
        var table = CsvData.Example.Table;
        var spec = Spec(CsvData.Example with { Inputs = ["island", "sex", "body_mass_g"] });
        Assert.Equal(["island: Biscoe", "island: Dream", "island: Torgersen", "sex: male", "body_mass_g"], DatasetBuilder.Build(spec).InputNames);
        var at = spec.CsvProblem!.TrainRows.ToList().IndexOf(3); // Adelie, Torgersen, then nothing but NA
        Assert.Equal("NA", table.Rows[3][5]);
        if (at >= 0)
        {
            Assert.Equal([0, 0, 1, 0, 0], DatasetBuilder.Build(spec).Train[at].Inputs);
        }
        else
        {
            Assert.Equal([0, 0, 1, 0, 0], DatasetBuilder.Build(spec).Test[spec.CsvProblem.TestRows.ToList().IndexOf(3)].Inputs);
        }
    }

    [Fact]
    public void TheAnswerDecidesTheOutput()
    {
        var species = Spec(CsvData.Example);
        Assert.Equal((3, ActivationKind.Softmax, LossKind.CategoricalCrossEntropy), (species.OutputCount, species.OutputActivation, species.Loss));

        var mass = species.WithCsv(CsvData.Example.WithAnswer(CsvData.Example.Table.Column("body_mass_g")!));
        Assert.Equal((1, ActivationKind.Linear, LossKind.MeanSquaredError), (mass.OutputCount, mass.OutputActivation, mass.Loss));
        Assert.DoesNotContain("body_mass_g", mass.Csv!.Inputs);
        Assert.False(mass.IsClassification);

        var sex = mass.WithCsv(mass.Csv.WithAnswer(CsvData.Example.Table.Column("sex")!));
        Assert.Equal((1, ActivationKind.Sigmoid, LossKind.BinaryCrossEntropy), (sex.OutputCount, sex.OutputActivation, sex.Loss));
        Assert.Equal(11, sex.CsvProblem!.RowsWithoutAnswer);

        var year = CsvData.Example.WithAnswer(CsvData.Example.Table.Column("year")!);
        Assert.Equal(["2007", "2008", "2009"], year.Groups);
        Assert.Empty((year with { AsGroups = false }).Groups);
    }

    [Fact]
    public void CorrectingTheAnswerKeepsTheInputsThatWerePicked()
    {
        var data = CsvData.Read("a.csv", Rows("price,rooms,town", i => $"{i * 100},{i % 4},{(i % 2 == 0 ? "a" : "b")}"));
        Assert.Equal("town", data.Answer);
        var price = data.WithAnswer(data.Table.Column("price")!);
        Assert.Equal(["rooms", "town"], price.Inputs); // town was only a guess
        var picked = price.Toggle(price.Table.Column("town")!);
        Assert.Equal(["price"], picked.WithAnswer(picked.Table.Column("rooms")!).Toggle(picked.Table.Column("town")!).Toggle(picked.Table.Column("town")!).Inputs.Except(["town"]));
    }

    [Fact]
    public void LearnsGroupsAndAmounts()
    {
        var species = Spec(null);
        var report = Report(species, 30);
        Assert.True(report.OnTest);
        Assert.True(report.Right > 0.95, $"{report.Right:P0}");
        Assert.InRange(report.Guessing, 0.3, 0.6);
        Assert.Equal("Adelie", report.GuessedGroup);
        Assert.Equal(report.Answers.Count, report.Mistakes.Cast<int>().Sum());
        Assert.Equal(report.Answers.Count(a => a.Said != a.Right), report.Worst.Count());

        var mass = species.WithCsv(species.CsvOrExample.WithAnswer(species.CsvOrExample.Table.Column("body_mass_g")!));
        report = Report(mass, 60);
        Assert.InRange(report.TypicalError!.Value, 150, 400); // grams
        Assert.InRange(report.Guessing, 550, 850);
    }

    private static CsvReport Report(ExperimentSpec spec, int epochs)
    {
        using var session = new TrainingSession(spec);
        session.TrainTo(epochs, CancellationToken.None);
        var report = CsvReport.Make(session.Current, spec, session.Data)!;
        if (report.Right is { } right)
        {
            Assert.Equal(session.Current.TestAccuracy!.Value, right, 1e-9);
        }

        return report;
    }

    [Fact]
    public void TheCodeTakesTheFilesOwnValues()
    {
        var nasty = CsvData.Read("n.csv", Rows("z,operator,colour \"} evil();", i => $"{i * 3},{(i % 3 == 0 ? "\"a\"\"; evil(); //\"" : i % 3 == 1 ? "b\\" : "ç")},{100 + 7 * i}"));
        foreach (var data in new[] { CsvData.Example, CsvData.Example with { Inputs = ["island", "sex", "body_mass_g"] }, CsvData.Example.WithAnswer(CsvData.Example.Table.Column("body_mass_g")!),
            CsvData.Example.WithAnswer(CsvData.Example.Table.Column("sex")!), nasty })
        {
            foreach (var hidden in new LayerSpec[][] { [], [new LayerSpec(4, ActivationKind.Tanh)] })
            {
                var spec = (Spec(data) with { HiddenLayers = hidden }).Normalised();
                using var session = new TrainingSession(spec);
                session.TrainTo(5, CancellationToken.None);
                var network = session.Current.Network.Clone();
                var predict = ExportTests.Compile(NetworkExport.CSharp("Mine", spec, session.Data, network, 5));
                var asks = NetworkUse.Asks(spec);
                for (var n = 0; n < 6; n++)
                {
                    var values = asks.Select(a => a.Choices is { } c ? n % c.Count : a.Min + n * (a.Max - a.Min) / 5).ToArray();
                    var expected = network.Forward(NetworkUse.Inputs(spec, values)).ToArray();
                    if (spec.CsvProblem!.Answer is not null)
                    {
                        expected[0] = spec.CsvProblem.Unscale(expected[0]);
                    }

                    var answer = predict.Invoke(null, asks.Zip(values, (a, v) => a.Choices is { } c ? c[(int)v] : (object)v).ToArray());
                    var actual = answer as float[] ?? [(float)answer!];
                    Assert.All(expected.Zip(actual), p => Assert.Equal(p.First, p.Second, 2e-4f * (1 + MathF.Abs(p.First))));
                }

                Assert.Contains("thenDivideBy", NetworkExport.Json(spec, session.Data, network, 5));
            }
        }
    }

    [Fact]
    public void IsSavedWithTheExperimentAndOnlyThen()
    {
        var data = CsvData.Read("mine.csv", Rows("a,b,kind", i => $"{i},{i * i},{(i % 2 == 0 ? "secret" : "open")}"));
        var spec = Spec(data);
        var opened = ExperimentSpec.FromJson(spec.ToJson());
        Assert.True(opened.IsSameAs(spec));
        Assert.Equal(DatasetBuilder.Build(spec).Train[3].Inputs, DatasetBuilder.Build(opened).Train[3].Inputs);
        Assert.DoesNotContain("secret", spec.WithProblem(ProblemKind.Circles).ToJson());
        Assert.Same(data, spec.WithProblem(ProblemKind.Circles).WithProblem(ProblemKind.Csv).Csv); // but it's still there to go back to
    }

    [Fact]
    public void MendsDataThatDoesntFit()
    {
        Assert.NotNull(DatasetBuilder.Build(Spec(CsvData.Example with { Answer = "gone" })));
        Assert.Equal(7, Spec(CsvData.Example with { Inputs = ["species", "gone"] }).Csv!.Inputs.Count);
        Assert.Null(Spec(CsvData.Example with { Text = "rubbish" }).Csv);
        Assert.Null(Spec(CsvData.Example with { Text = null! }).Csv);
        Assert.NotEmpty(Spec(CsvData.Example with { Inputs = null! }).Csv!.Inputs);
    }

    [Fact]
    public void KnowsWhatNeedsARestart()
    {
        var spec = Spec(CsvData.Example);
        Assert.False(spec.NeedsRestart(spec with { LearningRate = 1 }));
        Assert.True(spec.NeedsRestart(spec.WithCsv(CsvData.Example.Toggle(CsvData.Example.Table.Column("sex")!))));
        Assert.True(spec.NeedsRestart(spec with { DataSeed = 9 }));
        Assert.True(spec.NeedsRestart(spec with { Csv = CsvData.Example with { Text = CsvData.Example.Text.Replace("39.1", "39.2") } }));
    }

    [Fact]
    public void NeverHasMoreInputsThanCanBeDrawn()
    {
        var data = CsvData.Read("wide.csv", Rows(string.Join(",", Enumerable.Range(0, 40).Select(i => $"c{i}")), r => string.Join(",", Enumerable.Range(0, 40).Select(i => (r * (i + 3)) % 17)), 40));
        Assert.Equal(CsvData.MaxInputs, data.InputCount);
        var left = data.Table.Columns.First(c => !data.Inputs.Contains(c.Name) && c.Name != data.Answer);
        Assert.Same(data.Inputs, data.Toggle(left).Inputs);
    }
}
