using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>What the Digits page is working on.</summary>
public sealed class DigitsState : TrainedPage
{
    private sealed record Saved(ExperimentSpec Spec, SavedRun Run);

    private TrainingSession? _session;
    private SavedRun? _saved;

    /// <param name="own">The user's drawings to learn from too.</param>
    /// <param name="store">Where to keep what it learns.</param>
    public DigitsState(OwnDigits? own = null, TrainingStore? store = null) : base(store ?? new TrainingStore(), "digits")
    {
        if (Store.Open<Saved>(Name) is { Spec: not null, Run: not null } saved)
        {
            (Spec, _saved) = (saved.Spec, saved.Run);
        }

        Own = own ?? new OwnDigits();
        Own.Changed += () => _session?.AlsoLearn(Own.Examples, OwnDigits.Times);
    }

    public OwnDigits Own { get; }

    public ExperimentSpec Spec { get; private set; } = Usual;

    private static ExperimentSpec Usual => new()
    {
        HiddenLayers = [new LayerSpec(24, ActivationKind.ReLU)],
        OutputActivation = ActivationKind.Softmax,
        Loss = LossKind.CategoricalCrossEntropy,
        Initialiser = InitialiserKind.He,
        LearningRate = 0.002f,
        BatchSize = 32,
        L2 = 0.001f // without it a long run overfits: the test score holds up, but drawn 5s turn into 3s
    };

    /// <summary>Made on first use: loading the digits takes a moment.</summary>
    public TrainingSession Session => _session ?? Make();

    /// <summary>The digits with the user's own among them, for a sweep.</summary>
    public Dataset Data => Own.All.Count == 0 ? DigitsDataset.Load()
        : DigitsDataset.Load() with { Train = [.. DigitsDataset.Load().Train, .. Enumerable.Repeat(Own.Examples, OwnDigits.Times).SelectMany(e => e)] };

    public bool IsRunning => _session?.IsRunning ?? false;

    public List<List<(float X, float Y)>> Strokes { get; } = [];

    /// <summary>What the drawing on the pad was added to the user's own as, if it has been.</summary>
    public OwnDigit? Taught { get; set; }

    /// <param name="spec">The new settings. <see cref="ExperimentSpec.Normalised"/> isn't used: it's for the Lab's problems.</param>
    public void Change(ExperimentSpec spec)
    {
        var restart = Spec.NeedsRestart(spec);
        Spec = spec;
        if (restart)
        {
            Reset();
        }
        else
        {
            Session.Update(spec);
        }
    }

    public void Reset() => StartAgain(() =>
    {
        _session?.Dispose();
        (_session, _saved) = (null, null);
    });

    protected override object? Progress => _session is { } session ? (session.Current.Steps, Spec) : null;

    protected override bool Save() => _session?.Save() is { } run && Store.Save(Name, new Saved(Spec, run));

    public override void Dispose() => _session?.Dispose();

    private TrainingSession Make()
    {
        lock (Gate)
        {
            if (_session is not null)
            {
                return _session;
            }

            var data = DigitsDataset.Load();
            var saved = _saved;
            _saved = null;
            var session = Carry(saved, run => new TrainingSession(Spec, data, from: run), () =>
            {
                Spec = saved is null ? Spec : Usual; // what was saved is no use, and that may be why
                return new TrainingSession(Spec, data);
            });
            if (Own.All.Count > 0)
            {
                session.AlsoLearn(Own.Examples, OwnDigits.Times);
            }

            _session = session;
            IsKept();
            return session;
        }
    }
}
