using NeuralNetworkLab.Datasets;

namespace NeuralNetworkLab.Training;

/// <summary>What two experiments can be judged by.</summary>
public enum Score
{
    /// <summary>The share of answers that are right.</summary>
    Right,

    /// <summary>How far off an answer is on average, in the file's own units.</summary>
    Miss,

    Loss
}

/// <summary>One setting of two experiments, in words.</summary>
public sealed record ComparedSetting(string Name, string First, string Second)
{
    public bool IsSame => First == Second;
}

/// <summary>Two experiments side by side: what's different about them, and whether and how their results can be compared.</summary>
/// <param name="Second">The second one, with the first one's seed: a comparison isn't fair if one gets a luckier start.</param>
/// <param name="WhyNot">Why it would mean nothing to compare their results, or null if it can be done.</param>
/// <param name="Warning">What to bear in mind about the result, if anything.</param>
/// <param name="Score">What to judge them by.</param>
/// <param name="SameLoss">Whether their losses are the same measure, so can be compared and drawn on one chart.</param>
public sealed record Comparison(ExperimentSpec First, ExperimentSpec Second, IReadOnlyList<ComparedSetting> Settings, string? WhyNot, string? Warning, Score Score, bool SameLoss)
{
    public static Comparison Of(ExperimentSpec first, ExperimentSpec second)
    {
        var onlySeed = first.Seed != second.Seed;
        second = second with { Seed = first.Seed };
        var settings = first.Describe().Zip(second.Describe(), (a, b) => new ComparedSetting(a.Name, a.Value, b.Value)).ToArray();
        var whyNot = Mismatch(first, second) ?? (settings.All(s => s.IsSame)
            ? onlySeed ? "Only the seed is different, so any gap between them is luck. Use Sweep to see how much the seed matters." : "They have the same settings, so there's nothing to compare."
            : null);
        var score = first.IsClassification ? Score.Right : first.Group is ProblemGroup.Csv or ProblemGroup.Forecast ? Score.Miss : Score.Loss;
        var examples = DifferentExamples(first, second);
        // an amount is scaled by the rows it trains on, so with other rows the same loss is a different miss
        var sameScale = score != Score.Miss || (examples.Count == 0 && first.SeriesOrExample.Changes == second.SeriesOrExample.Changes);
        return new Comparison(first, second, settings, whyNot,
            examples.Count == 0 ? null : $"They aren't tested on the same examples, because of the difference in {Words(examples)}. Some of the gap may come from that, and more seeds can't rule it out.",
            score, first.Loss == second.Loss && first.OutputCount == second.OutputCount && sameScale);
    }

    /// <summary>What makes the results answers to different questions, if anything does.</summary>
    private static string? Mismatch(ExperimentSpec a, ExperimentSpec b)
    {
        if (a.Problem != b.Problem)
        {
            return "They're about different problems, so a better score wouldn't mean a better network.";
        }

        if (a.EffectiveClasses != b.EffectiveClasses)
        {
            return "They have different numbers of classes, and more classes are harder to tell apart.";
        }

        switch (a.Group)
        {
            case ProblemGroup.Csv when a.CsvOrExample.Text != b.CsvOrExample.Text:
            case ProblemGroup.Forecast when a.SeriesOrExample.Text != b.SeriesOrExample.Text:
                return "They learn from different files, so a better score wouldn't mean a better network.";
            case ProblemGroup.Csv when a.CsvOrExample.Answer != b.CsvOrExample.Answer || a.IsClassification != b.IsClassification:
            case ProblemGroup.Forecast when a.SeriesOrExample.Value != b.SeriesOrExample.Value || a.SeriesOrExample.When != b.SeriesOrExample.When:
                return "They learn to give different answers, so a better score wouldn't mean a better network.";
            case ProblemGroup.Table when !IsSame(a.Table, b.Table):
                return "They learn from different tables, so a better score wouldn't mean a better network.";
        }

        return HoldsBack(a) && (a.TestShare == 0) != (b.TestShare == 0)
            ? "Only one of them holds examples back to test on, so their scores don't measure the same thing."
            : null;
    }

    private static bool HoldsBack(ExperimentSpec s) => Problem.IsGenerated(s.Problem) || s.Group is ProblemGroup.Csv or ProblemGroup.Forecast;

    private static bool IsSame(TableData a, TableData b) => a.InputNames.SequenceEqual(b.InputNames) && a.OutputNames.SequenceEqual(b.OutputNames)
        && a.Rows.Count == b.Rows.Count && a.Rows.Zip(b.Rows).All(r => r.First.SequenceEqual(r.Second));

    /// <summary>The settings that give them different examples to be tested on.</summary>
    private static List<string> DifferentExamples(ExperimentSpec a, ExperimentSpec b)
    {
        var different = new List<string>();
        var generated = Problem.IsGenerated(a.Problem);
        void Add(bool matters, string name)
        {
            if (matters)
            {
                different.Add(name);
            }
        }

        Add(generated && a.SampleCount != b.SampleCount, "points");
        Add(generated && a.Noise != b.Noise, "noise");
        Add(HoldsBack(a) && a.TestShare != b.TestShare, "test share");
        Add((generated || a.Group == ProblemGroup.Csv) && a.DataSeed != b.DataSeed, "data seed");
        Add(a.Group == ProblemGroup.Forecast && b.Group == ProblemGroup.Forecast && a.TestShare == b.TestShare && !MostlyShared(a.SeriesProblem!.TestPlaces, b.SeriesProblem!.TestPlaces), "inputs, as some have gaps in them");
        return different;
    }

    /// <summary>Looking back a few more places moves the start of the test a little, which doesn't matter.</summary>
    private static bool MostlyShared(IReadOnlyList<int> a, IReadOnlyList<int> b) => a.Intersect(b).Count() >= 0.9 * Math.Max(a.Count, b.Count);

    private static string Words(IReadOnlyList<string> names) => names.Count == 1 ? names[0] : $"{string.Join(", ", names.Take(names.Count - 1))} and {names[^1]}";
}
