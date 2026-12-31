using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;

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
/// <param name="Reach">With a memory, the share of the blame that gets back to each value it read, earliest first.</param>
public sealed record SeriesReport(SeriesProblem Problem, bool OnTest, IReadOnlyList<SeriesAnswer> Answers, double TypicalError, double LastTime, double Repeating, double Outside, IReadOnlyList<float> Ahead,
    IReadOnlyList<float>? Reach = null)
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
            outside, now.Steps == 0 ? [] : problem.Ahead(network, 2 * problem.Data.Back), Reached(network, problem, places));
    }

    private static float[]? Reached(DenseNetwork network, SeriesProblem problem, IReadOnlyList<int> places)
    {
        if (network.Memory is not { } memory)
        {
            return null;
        }

        const int most = 60; // plenty for an average
        var shares = new float[memory.Steps];
        var counted = 0;
        for (var i = 0; i < places.Count; i += Math.Max(1, places.Count / most))
        {
            // only the shares matter, so any wrong answer will do to be blamed for
            var output = network.Forward(problem.Encode(problem.Given(places[i])))[0];
            network.Backward([output - 1], LossKind.MeanSquaredError);
            var blame = memory.BlameByStep();
            var total = blame.Sum();
            if (total > 0 && float.IsFinite(total))
            {
                counted++;
                for (var s = 0; s < shares.Length; s++)
                {
                    shares[s] += blame[s] / total;
                }
            }
        }

        return shares.Select(s => counted == 0 ? 0 : s / counted).ToArray();
    }
}
