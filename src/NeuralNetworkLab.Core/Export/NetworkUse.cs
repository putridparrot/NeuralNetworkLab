using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Export;

/// <summary>A value to ask a trained network about.</summary>
/// <param name="Name">What it's called on screen.</param>
/// <param name="Min">The smallest value the examples cover: outside them the network is guessing.</param>
/// <param name="Max">The largest.</param>
/// <param name="Usual">A value to start with, if there's an obvious one.</param>
/// <param name="Choices">The words to choose from, if it isn't a number. The value is then a place in this list.</param>
/// <param name="AnyLevel">Only the changes between it and the next matter, so there is no range to stay inside.</param>
public sealed record AskedValue(string Name, float Min, float Max, float? Usual = null, IReadOnlyList<string>? Choices = null, bool AnyLevel = false)
{
    public bool Covers(float value) => AnyLevel || (value >= Min && value <= Max);
}

/// <summary>Using a network once it's trained: which values to ask for, and how they become its inputs.</summary>
public static class NetworkUse
{
    /// <summary>The values a person gives. x₁², for instance, isn't one: it's worked out from x₁.</summary>
    public static IReadOnlyList<AskedValue> Asks(ExperimentSpec spec) => spec.Group switch
    {
        ProblemGroup.Table => spec.Table.InputNames.Select((n, i) => new AskedValue(n, spec.Table.Rows.Min(r => r[i]), spec.Table.Rows.Max(r => r[i]))).ToArray(),
        ProblemGroup.Csv => spec.CsvProblem!.Inputs.GroupBy(i => i.Column).Select(g => g.Key.Kind == CsvKind.Words
            ? new AskedValue(g.Key.Name, 0, g.Key.Groups.Count - 1, 0, g.Key.Groups)
            : new AskedValue(g.Key.Name, g.Single().Min, g.Single().Max, Rounded(g.Single().Average))).ToArray(),
        ProblemGroup.Forecast => SeriesAsks(spec.SeriesProblem!),
        ProblemGroup.Curve => [new AskedValue("x", -1, 1)],
        _ => Coordinates(spec).Select(c => new AskedValue(c == 0 ? "x₁" : "x₂", spec.Group == ProblemGroup.Gate ? 0 : -1, 1)).ToArray()
    };

    /// <summary>What the network is given for <paramref name="values"/>, which are in the order of <see cref="Asks"/>.</summary>
    public static float[] Inputs(ExperimentSpec spec, IReadOnlyList<float> values)
    {
        if (spec.Group == ProblemGroup.Table)
        {
            return [.. values];
        }

        if (spec.SeriesProblem is { } series)
        {
            return series.Encode([.. values]);
        }

        if (spec.CsvProblem is { } problem)
        {
            var given = Asks(spec).Zip(values).ToDictionary(a => a.First.Name, a => a.Second);
            return problem.Inputs.Select(i => i.Word is null ? i.Scale(given[i.Column.Name]) : i.Column.Groups[(int)given[i.Column.Name]] == i.Word ? 1 : 0).ToArray();
        }

        float[] point = [0, 0];
        foreach (var (coordinate, value) in Coordinates(spec).Zip(values))
        {
            point[coordinate] = value;
        }

        return InputFeatures.Values(spec.Features, point[0], point[1]);
    }

    /// <summary>
    /// The values before the one to forecast, earliest first, then those of the other columns. They start as the latest there
    /// are, so the answer is what comes next. One that isn't in the file yet starts as the last there was.
    /// </summary>
    private static AskedValue[] SeriesAsks(SeriesProblem series)
    {
        var changes = series.Data.Changes;
        var own = Enumerable.Range(0, series.Needed).Select(i => new AskedValue($"Back {series.Needed - i}", series.Min, series.Max, series.Latest?[i] ?? series.Average, AnyLevel: changes));
        return [.. own, .. series.Others.SelectMany(o => o.Offsets.Select(offset =>
        {
            var place = series.Values.Count - offset;
            while (place > 0 && float.IsNaN(o.At(place)))
            {
                place--;
            }

            var usual = float.IsNaN(o.At(place)) ? o.Min : o.At(place);
            var name = SeriesInput.When(offset, o.Column.Name);
            return o.Column.Kind == CsvKind.Words ? new AskedValue(name, 0, o.Column.Groups.Count - 1, usual, o.Column.Groups) : new AskedValue(name, o.Min, o.Max, usual, AnyLevel: changes);
        }))];
    }

    /// <summary>To three figures: 43.9219 is a strange number to be offered.</summary>
    private static float Rounded(float value)
    {
        var size = value == 0 ? 1 : Math.Pow(10, Math.Floor(Math.Log10(Math.Abs(value))) - 2);
        return (float)(Math.Round(value / size) * size);
    }

    /// <summary>Which of x₁ (0) and x₂ (1) the chosen inputs depend on.</summary>
    internal static int[] Coordinates(ExperimentSpec spec)
    {
        var first = spec.Features.Any(f => f is InputFeature.X1 or InputFeature.X1Squared or InputFeature.X1TimesX2 or InputFeature.SinX1);
        var second = spec.Features.Any(f => f is InputFeature.X2 or InputFeature.X2Squared or InputFeature.X1TimesX2 or InputFeature.SinX2);
        return [.. first ? [0] : Array.Empty<int>(), .. second ? [1] : Array.Empty<int>()];
    }
}
