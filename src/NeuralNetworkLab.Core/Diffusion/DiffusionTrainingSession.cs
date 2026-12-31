using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Diffusion;

/// <param name="Neurons">In each of its two hidden layers.</param>
public sealed record DiffusionSpec(int Neurons = 128, float LearningRate = 0.001f, int Seed = 1);

/// <param name="Steps">Batches learnt from.</param>
/// <param name="Loss">How far off its guesses at the clean pictures are, smoothed.</param>
public sealed record DiffusionSnapshot(DenseNetwork Network, long Steps, double Loss, IReadOnlyList<LossPoint> History, bool Diverged);

/// <summary>Teaches a network to see through noise: take a real digit, put noise on it, and have it say what's underneath.</summary>
public sealed class DiffusionTrainingSession : BackgroundTrainer
{
    private const int BatchSize = 32;
    private const int MaxHistory = 1000;

    private static readonly Lazy<(float[] Pixels, int Digit)[]> Pictures = new(() =>
        [.. DigitsDataset.Load().Train.Select(s => (s.Inputs.Select(p => 2 * p - 1).ToArray(), s.Class))]);

    private static readonly Lazy<double> Average = new(() => Pictures.Value.GroupBy(p => p.Digit).Sum(same =>
    {
        var average = Enumerable.Range(0, DigitsDataset.Pixels).Select(i => same.Average(p => p.Pixels[i])).ToArray();
        return same.Sum(p => p.Pixels.Select((v, i) => (v - average[i]) * (v - average[i])).Average());
    }) / Pictures.Value.Length);

    private readonly DenseNetwork _network;
    private readonly Optimiser _optimiser = new Adam();
    private readonly Random _random;
    private readonly List<LossPoint> _history = [];
    private int _historyEvery = 10;
    private long _steps;
    private double _loss;
    private volatile DiffusionSpec _spec;
    private volatile DiffusionSnapshot _current;

    /// <param name="from">What to carry on from, saved from a session with as many neurons.</param>
    /// <exception cref="InvalidDataException"><paramref name="from"/> is from another network, or damaged.</exception>
    public DiffusionTrainingSession(DiffusionSpec spec, SavedRun? from = null)
    {
        _spec = spec;
        _random = new Random(spec.Seed);
        _network = Denoiser.Create(spec.Neurons, spec.Seed);
        if (from is not null)
        {
            from.CopyTo(_network.Parameters);
            _optimiser = from.RestoreOptimiser(_network.Parameters);
            (_steps, _historyEvery) = (from.Steps, from.HistoryEvery);
            _history.AddRange(from.History);
            _loss = _history.Count > 0 ? _history[^1].Train : 0;
            _random = new Random(unchecked(spec.Seed + (int)_steps));
        }

        _current = Snapshot();
    }

    /// <summary>The loss for ignoring the noisy picture and always answering with the average of that digit.</summary>
    public static double AverageLoss => Average.Value;

    public DiffusionSnapshot Current => _current;

    /// <summary>Applies a new learning rate. Another number of neurons needs a new session.</summary>
    public void Update(DiffusionSpec spec) => _spec = spec;

    /// <summary>What it has learnt, to carry on from another time, or null if there's nothing worth keeping.</summary>
    public SavedRun? Save()
    {
        SavedRun? saved = null;
        WithState(() => saved = _steps == 0 || !double.IsFinite(_loss) ? null
            : SavedRun.Of(_network.Parameters, OptimiserKind.Adam, _optimiser, _steps, (int)_steps, _history, _historyEvery));
        return saved;
    }

    /// <summary>Some batches, then stop.</summary>
    public void Step(int batches = 1)
    {
        Pause();
        WithState(() =>
        {
            for (var i = 0; i < batches && Advance(); i++)
            {
            }
        });
    }

    protected override bool Advance()
    {
        if (!double.IsFinite(_loss))
        {
            return false;
        }

        _network.ClearGradients();
        double loss = 0;
        for (var i = 0; i < BatchSize; i++)
        {
            var (clean, digit) = Pictures.Value[_random.Next(Pictures.Value.Length)];
            var level = _random.Next(1, Denoiser.Levels + 1);
            var output = _network.Forward(Denoiser.Inputs(Denoiser.Mix(clean, Denoiser.Noise(_random), level), level, digit));
            loss += Losses.Loss.Value(LossKind.MeanSquaredError, output, clean) / BatchSize;
            _network.Backward(clean, LossKind.MeanSquaredError);
        }

        foreach (var parameter in _network.Parameters)
        {
            for (var i = 0; i < parameter.Count; i++)
            {
                parameter.Gradients[i] /= BatchSize;
            }
        }

        _optimiser.Update(_network.Parameters, _spec.LearningRate);
        _steps++;
        _loss = _steps == 1 ? loss : 0.98 * _loss + 0.02 * loss; // smoothed: it depends a lot on how much noise there was
        if (_steps % _historyEvery == 0)
        {
            _history.Add(new LossPoint((int)_steps, _loss, null));
            if (_history.Count > MaxHistory)
            {
                _historyEvery *= 2;
                _history.RemoveAll(p => p.Epoch % _historyEvery != 0);
            }
        }

        return double.IsFinite(_loss);
    }

    protected override void Publish() => _current = Snapshot();

    private DiffusionSnapshot Snapshot() => new(_network.Clone(), _steps, _loss, _history.ToArray(), !double.IsFinite(_loss));
}
