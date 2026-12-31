using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;

namespace NeuralNetworkLab.Training;

/// <summary>
/// Trains one network on one dataset. The whole of learning is in <see cref="TrainBatch"/>: guess, measure the error,
/// find each weight's part in it, nudge the weights, repeat.
/// </summary>
public sealed class TrainingSession : BackgroundTrainer
{
    private const int MaxHistory = 1000;

    private readonly DenseNetwork _network;
    private readonly Random _random;
    private IReadOnlyList<Sample> _examples;
    private int[] _order; // places in _examples
    private readonly List<LossPoint> _history = [];
    private readonly double[] _gradientSizes;
    private readonly int[][] _dead;
    private int _historyEvery = 1;
    private int _position;
    private int _epoch;
    private long _steps;
    private bool _diverged;
    private bool _changedByHand;
    private Optimiser _optimiser;
    private OptimiserKind _optimiserKind;
    private (double Loss, double? Accuracy) _train;
    private (double Loss, double? Accuracy)? _test;
    private volatile ExperimentSpec _spec;
    private volatile TrainingSnapshot _current;

    /// <param name="from">What to carry on from, saved from a session with the same settings.</param>
    /// <exception cref="InvalidDataException"><paramref name="from"/> is from another network, or damaged.</exception>
    public TrainingSession(ExperimentSpec spec, Dataset? dataset = null, DenseNetwork? network = null, SavedRun? from = null)
    {
        _spec = dataset is null ? spec.Normalised() : spec;
        Data = dataset ?? DatasetBuilder.Build(_spec);
        _network = network ?? DenseNetwork.Create(Data.InputNames.Count, _spec.HiddenLayers, Data.OutputNames.Count, _spec.OutputActivation, _spec.Initialiser, _spec.Seed, _spec.Filters,
            _spec.Memory, _spec.Memory > 0 ? _spec.SeriesOrExample.Back : 0, _spec.Skips);
        _random = new Random(_spec.Seed);
        _examples = Data.Train;
        _order = Enumerable.Range(0, Data.Train.Count).ToArray();
        _random.Shuffle(_order);
        _optimiserKind = _spec.Optimiser;
        _optimiser = Optimiser.Create(_optimiserKind);
        _gradientSizes = new double[_network.Layers.Count];
        _dead = [.. _network.Layers.Select(_ => Array.Empty<int>())];
        if (from is not null)
        {
            from.CopyTo(_network.Parameters);
            (_optimiserKind, _optimiser) = (from.Optimiser, from.RestoreOptimiser(_network.Parameters));
            (_epoch, _steps, _historyEvery) = (from.Epoch, from.Steps, from.HistoryEvery);
            _history.AddRange(from.History);
            _random = new Random(unchecked(_spec.Seed + (int)_steps)); // not the same order all over again
            _changedByHand = true;
        }

        Evaluate();
        if (from is null)
        {
            Record();
        }

        _current = Snapshot();
    }

    public Dataset Data { get; }

    /// <summary>The latest published state.</summary>
    public TrainingSnapshot Current => _current;

    public ExperimentSpec Spec => _spec;

    /// <summary>
    /// Applies settings that can change mid-run (learning rate, batch size, optimiser, regularisation). The rest need a
    /// new session: see <see cref="ExperimentSpec.NeedsRestart"/>.
    /// </summary>
    public void Update(ExperimentSpec spec) => _spec = spec;

    /// <summary>What it has learnt, to carry on from another time, or null if there's nothing worth keeping.</summary>
    public SavedRun? Save()
    {
        SavedRun? saved = null;
        WithState(() => saved = _diverged || (_steps == 0 && !_changedByHand) ? null
            : SavedRun.Of(_network.Parameters, _optimiserKind, _optimiser, _steps, _epoch, _history, _historyEvery));
        return saved;
    }

    /// <summary>One batch, then stop.</summary>
    public void StepBatch()
    {
        Pause();
        WithState(() =>
        {
            if (!_diverged)
            {
                TrainBatch(_spec);
                Evaluate();
            }
        });
    }

    /// <summary>One pass over the training examples, then stop.</summary>
    public void StepEpoch()
    {
        Pause();
        WithState(() => Advance());
    }

    /// <summary>Trains until a number of epochs have been done in all, on the calling thread.</summary>
    public void TrainTo(int epochs, CancellationToken stop) => WithState(() =>
    {
        while (_epoch < epochs && !stop.IsCancellationRequested && Advance())
        {
        }
    });

    /// <summary>
    /// Learns from these as well as the data from now on, in place of any given before. What it has learnt so far is kept, and
    /// the training score is still for the data alone.
    /// </summary>
    /// <param name="extra">The examples to add.</param>
    /// <param name="times">How often each comes up in an epoch: a few would hardly count among thousands.</param>
    public void AlsoLearn(IReadOnlyList<Sample> extra, int times) => WithState(() =>
    {
        _examples = extra.Count == 0 ? Data.Train : [.. Data.Train, .. Enumerable.Repeat(extra, times).SelectMany(e => e)];
        _order = Enumerable.Range(0, _examples.Count).ToArray();
        _random.Shuffle(_order);
        _position = 0;
    });

    /// <summary>Changes one weight, or a neuron's bias (<paramref name="input"/> null), by hand.</summary>
    public void SetWeight(int layer, int neuron, int? input, float value) => WithState(() =>
    {
        var target = _network.Layers[layer];
        if (input is { } i)
        {
            target.Weights[neuron, i] = value;
        }
        else
        {
            target.Biases[neuron, 0] = value;
        }

        _changedByHand = true;

        Evaluate();
    });

    protected override bool Advance()
    {
        if (_diverged)
        {
            return false;
        }

        var spec = _spec;
        while (!TrainBatch(spec))
        {
        }

        Evaluate();
        Record();
        return !_diverged;
    }

    /// <summary>One step of learning. True when it finished an epoch.</summary>
    private bool TrainBatch(ExperimentSpec spec)
    {
        if (_optimiserKind != spec.Optimiser)
        {
            _optimiserKind = spec.Optimiser;
            _optimiser = Optimiser.Create(_optimiserKind);
        }

        var count = Math.Min(spec.BatchSize, _order.Length - _position);
        _network.ClearGradients();
        for (var i = 0; i < count; i++)
        {
            var sample = _examples[_order[_position + i]];
            _network.Forward(sample.Inputs, spec.Dropout, _random);
            _network.Backward(sample.Target, spec.Loss);
        }

        Average(count, spec);
        _optimiser.Update(_network.Parameters, spec.LearningRate);
        _steps++;
        _position += count;
        if (_position < _order.Length)
        {
            return false;
        }

        _position = 0;
        _epoch++;
        _random.Shuffle(_order); // a new order each time, so the batches differ
        return true;
    }

    /// <summary>The batch's average gradient, plus the pull towards smaller weights that L1 and L2 add.</summary>
    private void Average(int count, ExperimentSpec spec)
    {
        for (var l = 0; l < _network.Layers.Count; l++)
        {
            _gradientSizes[l] = Average(_network.Layers[l].Weights, _network.Layers[l].Biases, count, spec);
        }

        if (_network.Filters is { } filters)
        {
            Average(filters.Weights, filters.Biases, count, spec);
        }

        if (_network.Memory is { } memory)
        {
            Average(memory.Weights, memory.Biases, count, spec);
            Average(memory.MemoryWeights, null, count, spec);
        }
    }

    /// <summary>Gives back the average size of the weights' gradients, before L1 and L2.</summary>
    private static double Average(Parameter weights, Parameter? biases, int count, ExperimentSpec spec)
    {
        double size = 0;
        for (var i = 0; i < weights.Count; i++)
        {
            weights.Gradients[i] /= count;
            size += Math.Abs(weights.Gradients[i]);
            weights.Gradients[i] += spec.L2 * weights.Values[i] + spec.L1 * MathF.Sign(Finite(weights.Values[i]));
        }

        for (var i = 0; i < biases?.Count; i++)
        {
            biases.Gradients[i] /= count;
        }

        return size / weights.Count;
    }

    private static float Finite(float value) => float.IsNaN(value) ? 0 : value; // Math.Sign throws on NaN

    private void Evaluate()
    {
        var active = _network.Layers.Select(l => new bool[l.NeuronCount]).ToArray();
        _train = Measure(Data.Train, active);
        for (var l = 0; l < active.Length; l++)
        {
            _dead[l] = _network.Layers[l].Activation == ActivationKind.ReLU ? [.. Enumerable.Range(0, active[l].Length).Where(n => !active[l][n])] : [];
        }

        _test = Data.Test.Count > 0 ? Measure(Data.Test, null) : null;
        _diverged = !double.IsFinite(_train.Loss) || _train.Loss > 1e6;
    }

    private (double Loss, double? Accuracy) Measure(IReadOnlyList<Sample> samples, bool[][]? active)
    {
        double loss = 0;
        var correct = 0;
        foreach (var sample in samples)
        {
            var output = _network.Forward(sample.Inputs);
            loss += Loss.Value(_spec.Loss, output, sample.Target);
            if (Data.IsClassification && Data.IsCorrect(output, sample.Target))
            {
                correct++;
            }

            for (var l = 0; active is not null && l < active.Length; l++)
            {
                var sums = _network.Layers[l].Sums;
                for (var n = 0; n < sums.Length; n++)
                {
                    active[l][n] |= !(sums[n] <= 0); // not its output, which may have a skip added
                }
            }
        }

        return (loss / samples.Count, Data.IsClassification ? (double)correct / samples.Count : null);
    }

    /// <summary>Adds to the loss history. When it gets long, every other point goes and half as many are added from then on.</summary>
    private void Record()
    {
        if (_epoch % _historyEvery != 0 || _diverged)
        {
            return;
        }

        _history.Add(new LossPoint(_epoch, _train.Loss, _test?.Loss));
        if (_history.Count > MaxHistory)
        {
            _historyEvery *= 2;
            _history.RemoveAll(p => p.Epoch % _historyEvery != 0);
        }
    }

    protected override void Publish() => _current = Snapshot();

    private TrainingSnapshot Snapshot() => new(_network.Clone(), _epoch, _steps, _train.Loss, _test?.Loss, _train.Accuracy, _test?.Accuracy,
        _history.ToArray(), _gradientSizes.Zip(_dead, (g, d) => new LayerHealth(g, d)).ToArray(), _diverged);
}
