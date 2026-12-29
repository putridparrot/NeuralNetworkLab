using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Language;

/// <summary>A tiny GPT experiment's settings.</summary>
public sealed record GptSpec
{
    public GptShape Shape { get; init; } = new();
    public float LearningRate { get; init; } = 0.003f;
    public int BatchSize { get; init; } = 8;
    public int Seed { get; init; } = 1;
}

/// <summary>Something the model wrote part-way through training.</summary>
public sealed record GptSample(long Step, string Text);

public sealed record GptSnapshot(TinyGpt Model, long Steps, double Loss, IReadOnlyList<LossPoint> History, IReadOnlyList<GptSample> Samples, bool Diverged);

/// <summary>
/// Trains a tiny GPT: take random stretches of the text, have the model guess every next character, and nudge the
/// parameters towards the ones that really came next.
/// </summary>
public sealed class GptTrainingSession : BackgroundTrainer
{
    private const int MaxHistory = 1000;
    private const int SampleLength = 120;

    private readonly TinyGpt _model;
    private readonly int[] _text;
    private readonly Random _random;
    private readonly Adam _optimiser = new();
    private readonly List<LossPoint> _history = [];
    private readonly List<GptSample> _samples = [];
    private int _historyEvery = 10;
    private long _steps;
    private double _loss;
    private volatile GptSpec _spec;
    private volatile GptSnapshot _current;

    public GptTrainingSession(GptSpec spec, string text)
    {
        if (text.Length < MinimumText(spec.Shape))
        {
            throw new ArgumentException($"The text needs at least {MinimumText(spec.Shape)} characters for this context length.", nameof(text));
        }

        _spec = spec;
        Tokeniser = new Tokeniser(text);
        _text = Tokeniser.Encode(text);
        _model = TinyGpt.Create(spec.Shape, Tokeniser.Count, spec.Seed);
        _random = new Random(spec.Seed);
        _loss = StartingLoss;
        _history.Add(new LossPoint(0, _loss, null));
        Write();
        _current = Snapshot();
    }

    public static int MinimumText(GptShape shape) => shape.ContextLength + 2;

    public Tokeniser Tokeniser { get; }
    public GptSnapshot Current => _current;

    /// <summary>The loss of knowing nothing: every character equally likely.</summary>
    public double StartingLoss => Math.Log(Tokeniser.Count);

    /// <summary>Applies a new learning rate or batch size mid-run.</summary>
    public void Update(GptSpec spec) => _spec = spec;

    public void Step()
    {
        Pause();
        WithState(() => Advance());
    }

    protected override bool Advance()
    {
        var spec = _spec;
        var starts = Enumerable.Range(0, spec.BatchSize).Select(_ => _random.Next(_text.Length - spec.Shape.ContextLength)).ToArray();
        var results = new (double Loss, IReadOnlyList<Matrix> Leaves)[starts.Length];

        // examples in a batch don't affect each other, so they can be worked on at the same time
        Parallel.For(0, starts.Length, i =>
        {
            // the answers are the same text, one character along
            var pass = _model.Forward(_text.AsSpan(starts[i], spec.Shape.ContextLength));
            var loss = pass.Scores.CrossEntropy(_text.AsSpan(starts[i] + 1, spec.Shape.ContextLength));
            loss.Backward();
            results[i] = (loss.Values[0], pass.Leaves);
        });

        for (var p = 0; p < _model.Parameters.Count; p++)
        {
            var parameter = _model.Parameters[p];
            parameter.ClearGradients();
            foreach (var (_, leaves) in results) // always in this order, so a seed always gives the same run
            {
                Matrix.AddScaled(parameter.Gradients, leaves[p].Gradients, 1f / results.Length);
            }
        }

        LimitGradients(_model.Parameters, 1);
        _optimiser.Update(_model.Parameters, spec.LearningRate);
        _steps++;

        var batchLoss = results.Average(r => r.Loss);
        _loss = _steps == 1 ? batchLoss : 0.95 * _loss + 0.05 * batchLoss; // smoothed: batches vary a lot
        if (_steps % _historyEvery == 0)
        {
            _history.Add(new LossPoint((int)_steps, _loss, null));
            if (_history.Count > MaxHistory)
            {
                _historyEvery *= 2;
                _history.RemoveAll(h => h.Epoch % _historyEvery != 0);
            }
        }

        // often at first, when it changes fastest: 50, 100, 200, 400...
        if (_steps >= 50 && (_steps % 1000 == 0 || (_steps < 1000 && _steps % 50 == 0 && long.IsPow2(_steps / 50))))
        {
            Write();
        }

        return double.IsFinite(_loss);
    }

    /// <summary>Scales the gradients down together when they're large, so one odd batch can't throw the model off.</summary>
    private static void LimitGradients(IReadOnlyList<Parameter> parameters, float limit)
    {
        double squares = 0;
        foreach (var p in parameters)
        {
            foreach (var g in p.Gradients)
            {
                squares += g * g;
            }
        }

        var size = Math.Sqrt(squares);
        if (size > limit)
        {
            var scale = (float)(limit / size);
            foreach (var p in parameters)
            {
                for (var i = 0; i < p.Count; i++)
                {
                    p.Gradients[i] *= scale;
                }
            }
        }
    }

    private void Write()
    {
        // its own randomness, so writing samples doesn't change the training
        var tokens = Sampler.Generate(_model, _text[..1], SampleLength, 0.8f, 0, new Random(_spec.Seed));
        _samples.Add(new GptSample(_steps, Tokeniser.Decode(tokens)));
    }

    protected override void Publish() => _current = Snapshot();

    private GptSnapshot Snapshot() => new(_model.Clone(), _steps, _loss, _history.ToArray(), _samples.ToArray(), !double.IsFinite(_loss));
}
