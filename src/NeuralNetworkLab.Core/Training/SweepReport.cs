namespace NeuralNetworkLab.Training;

/// <summary>How one value did over all its seeds.</summary>
/// <param name="Scores">Each finished run's seed and score, leaving out any that blew up.</param>
/// <param name="Average">The scores' average, or null if there are none.</param>
/// <param name="BlewUp">How many runs blew up.</param>
public sealed record SweepRow(int Value, IReadOnlyList<(int Seed, double Score)> Scores, double? Average, int BlewUp);

/// <summary>What a sweep found: how each value did, which is best, and which can't be told apart from the best.</summary>
/// <param name="Best">The value with the best average, or null if every value had a run that blew up.</param>
/// <param name="TooClose">Values whose gap to the best could easily be luck.</param>
/// <param name="Enough">Whether every value has enough runs to judge.</param>
public sealed record SweepReport(IReadOnlyList<SweepRow> Rows, int? Best, IReadOnlyList<int> TooClose, bool Enough)
{
    public const int FewestSeeds = 3;

    /// <param name="values">How many values were tried.</param>
    /// <param name="byLoss">Judge by the loss, where less is better, rather than the share right.</param>
    public static SweepReport From(int values, IReadOnlyList<SweepRun> runs, bool byLoss) => From(values, runs, byLoss ? Score.Loss : Score.Right);

    /// <param name="values">How many values were tried.</param>
    public static SweepReport From(int values, IReadOnlyList<SweepRun> runs, Score by)
    {
        var rows = Enumerable.Range(0, values).Select(v =>
        {
            var mine = runs.Where(r => r.Value == v).ToArray();
            var scores = mine.Where(r => !r.BlewUp).Select(r => (r.Seed, by switch { Score.Loss => r.Loss, Score.Miss => r.Miss ?? 0, _ => r.Right ?? 0 })).OrderBy(s => s.Seed).ToArray();
            return new SweepRow(v, scores, scores.Length == 0 ? null : scores.Average(s => s.Item2), mine.Length - scores.Length);
        }).ToArray();

        // an average that leaves out failures would flatter a value that fails
        var steady = rows.Where(r => r.BlewUp == 0 && r.Average is not null).ToArray();
        var best = by == Score.Right ? steady.MaxBy(r => r.Average) : steady.MinBy(r => r.Average);
        var tooClose = best is null ? [] : steady.Where(r => r != best && !IsClear(best, r)).Select(r => r.Value).ToArray();
        return new SweepReport(rows, best?.Value, tooClose, rows.All(r => r.Scores.Count + r.BlewUp >= FewestSeeds));
    }

    /// <summary>
    /// Whether two values really differ: a paired t-test at 95%. Each seed is tried with both, so it looks at the gap
    /// seed by seed, and asks whether the average gap is large next to how much the gaps vary.
    /// </summary>
    private static bool IsClear(SweepRow a, SweepRow b)
    {
        var gaps = a.Scores.Join(b.Scores, x => x.Seed, y => y.Seed, (x, y) => x.Score - y.Score).ToArray();
        if (gaps.Length < FewestSeeds)
        {
            return false;
        }

        var average = gaps.Average();
        var variance = gaps.Sum(g => (g - average) * (g - average)) / (gaps.Length - 1);
        return Math.Abs(average) > Critical(gaps.Length - 1) * Math.Sqrt(variance / gaps.Length) + 1e-9;
    }

    // Student's t, two-sided 95%, by degrees of freedom. In between, the stricter neighbour.
    private static double Critical(int freedom) => freedom switch
    {
        <= 2 => 4.303, 3 => 3.182, 4 => 2.776, 5 => 2.571, 6 => 2.447, 7 => 2.365, 8 => 2.306, 9 => 2.262, < 14 => 2.228, < 19 => 2.145, _ => 2.093
    };

    /// <summary>The average loss at each epoch, over the seeds that didn't blow up. It's what the curves chart draws.</summary>
    public static IReadOnlyList<(double X, double Value)> Curve(int value, IReadOnlyList<SweepRun> runs)
    {
        var curves = runs.Where(r => r.Value == value && !r.BlewUp).Select(r => r.Curve).ToArray();
        return curves.Length == 0 ? [] : curves[0].Select((p, i) => (p.Epoch, curves.Average(c => c[i].Loss))).ToArray();
    }

    /// <summary>The result in words.</summary>
    /// <param name="names">The values' names.</param>
    /// <param name="thing">What each of them is.</param>
    public string Verdict(IReadOnlyList<string> names, string thing = "value")
    {
        if (!Enough)
        {
            return $"There aren't enough runs to judge. It takes at least {FewestSeeds} seeds for each {thing}.";
        }

        if (Best is not { } best)
        {
            return $"Every {thing} blew up at least once, so none of them can be relied on. Try a lower learning rate.";
        }

        var failed = Rows.Where(r => r.BlewUp > 0).Select(r => names[r.Value]).ToArray();
        var warning = failed.Length == 0 ? "" : $" {List(failed)} blew up at least once, so {(failed.Length == 1 ? "it isn't" : "they aren't")} in the running.";
        var rivals = Rows.Count - failed.Length - 1;
        if (rivals == 0)
        {
            return $"Only {names[best]} got through every run.{warning}";
        }

        if (TooClose.Count == 0)
        {
            return $"{names[best]} did best, by more than luck is likely to explain.{warning}";
        }

        var level = TooClose.Where(v => Math.Abs(Rows[v].Average!.Value - Rows[best].Average!.Value) < 1e-9).ToArray();
        var close = TooClose.Except(level).Select(v => names[v]).ToArray();
        var leads = level.Length == 0 ? $"{names[best]} has the best average" : $"{List(level.Prepend(best).Select(v => names[v]).ToArray())} share the best average";
        if (TooClose.Count == rivals)
        {
            return $"No clear winner. {leads}{(close.Length == 0 ? "" : $", {(level.Length == 0 ? "but the gaps" : "and the gaps to the rest")} are small enough to be luck")}. More seeds might settle it.{warning}";
        }

        return $"{leads}{(close.Length == 0 ? "" : $", but {List(close)} {(close.Length == 1 ? "is" : "are")} too close to call")}. The rest did worse.{warning}";
    }

    private static string List(IReadOnlyList<string> names) =>
        names.Count == 1 ? names[0] : $"{string.Join(", ", names.Take(names.Count - 1))} and {names[^1]}";
}
