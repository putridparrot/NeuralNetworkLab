using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>What the Digits page is working on when it squeezes and redraws them.</summary>
public sealed class DigitMapState : TrainedPage
{
    private sealed record Saved(ExperimentSpec Spec, SavedRun Run);

    private TrainingSession? _session;
    private SavedRun? _saved;

    /// <param name="store">Where to keep what it learns.</param>
    public DigitMapState(TrainingStore store) : base(store, "digits-map")
    {
        // the page counts on there being a middle layer, to squeeze them into
        if (Store.Open<Saved>(Name) is { Spec.HiddenLayers.Count: 3, Run: not null } saved)
        {
            (Spec, _saved) = (saved.Spec, saved.Run);
        }
    }

    public ExperimentSpec Spec { get; private set; } = Autoencoder.Spec();

    /// <summary>How many numbers each picture is squeezed into.</summary>
    public int Numbers => Spec.HiddenLayers[1].Neurons;

    /// <summary>Made on first use: loading the digits takes a moment.</summary>
    public TrainingSession Session => _session ?? Make();

    public bool IsRunning => _session?.IsRunning ?? false;

    /// <summary>The digits picked out in colour on the map: a place for each colour, empty if it isn't used.</summary>
    public int?[] Shown { get; } = [0, 1, 4];

    /// <summary>Where the pointer is on the map, as shares of it from the top left.</summary>
    public (float X, float Y) At { get; set; } = (0.5f, 0.5f);

    public void Squeeze(int numbers)
    {
        Spec = Autoencoder.Spec(numbers) with { LearningRate = Spec.LearningRate };
        Reset();
    }

    public void SetLearningRate(float rate)
    {
        Spec = Spec with { LearningRate = rate };
        _session?.Update(Spec);
    }

    /// <summary>Picks a digit out, or stops. There are only as many colours as can be told apart, so the first makes way for a fourth.</summary>
    public void Pick(int digit)
    {
        if (Array.IndexOf(Shown, digit) is >= 0 and var on)
        {
            Shown[on] = null;
            return;
        }

        Shown[Math.Max(0, Array.IndexOf(Shown, null))] = digit;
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

            var saved = _saved;
            _saved = null;
            _session = Carry(saved, run => new TrainingSession(Spec, Autoencoder.Data, from: run), () =>
            {
                Spec = saved is null ? Spec : Autoencoder.Spec(); // what was saved is no use, and that may be why
                return new TrainingSession(Spec, Autoencoder.Data);
            });
            IsKept();
            return _session;
        }
    }
}
