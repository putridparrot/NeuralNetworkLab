using NeuralNetworkLab.Datasets;

namespace NeuralNetworkLab.Training;

/// <param name="Place">Where in the series it is (see <see cref="SeriesProblem.TimeOf"/>).</param>
public sealed record SeriesAnswer(int Place, float Right, float Said)
{
    public float Miss => float.IsNaN(Said) ? float.MaxValue : MathF.Abs(Said - Right);
}

/// <summary>How a network does at forecasting, in the series' own units.</summary>
/// <param name="OnTest">Whether these are later values it never trained on.</param>
/// <param name="TypicalError">How far off it is on average, one step ahead.</param>
/// <param name="LastTime">The same score for not learning at all: saying the latest value again.</param>
/// <param name="Repeating">The same for repeating <see cref="SeriesProblem.Repeat"/>, the simple rule that did best on the values it learns from.</param>
/// <param name="Outside">The share of right answers beyond anything it learnt from.</param>
/// <param name="Ahead">What it says comes after the end.</param>
public sealed record SeriesReport(SeriesProblem Problem, bool OnTest, IReadOnlyList<SeriesAnswer> Answers, double TypicalError, double LastTime, double Repeating, double Outside, IReadOnlyList<float> Ahead)
{
    public IEnumerable<SeriesAnswer> Worst => Answers.OrderByDescending(a => a.Miss);

    public static SeriesReport? Make(TrainingSnapshot now, ExperimentSpec spec)
    {
        if (spec.SeriesProblem is not { } problem)
        {
            return null;
        }

        var onTest = problem.TestPlaces.Count > 0;
        var places = onTest ? problem.TestPlaces : problem.TrainPlaces;
        var network = now.Network.Clone();
        var answers = places.Select(p => new SeriesAnswer(p, problem.Values[p], problem.Forecast(network, p))).ToArray();
        var outside = problem.Data.Changes ? 0 : answers.Average(a => a.Right < problem.Min || a.Right > problem.Max ? 1.0 : 0);
        return new SeriesReport(problem, onTest, answers, answers.Average(a => (double)a.Miss), problem.RepeatMiss(1, false, places), problem.RepeatMiss(problem.Repeat, problem.RepeatsChange, places),
            outside, now.Steps == 0 ? [] : problem.Ahead(network, 2 * problem.Data.Back));
    }
}
