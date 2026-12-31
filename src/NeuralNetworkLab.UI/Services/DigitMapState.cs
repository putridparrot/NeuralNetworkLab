using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>What the Digits page is working on when it squeezes and redraws them.</summary>
public sealed class DigitMapState : IDisposable
{
    private TrainingSession? _session;

    public ExperimentSpec Spec { get; private set; } = Autoencoder.Spec();

    /// <summary>How many numbers each picture is squeezed into.</summary>
    public int Numbers => Spec.HiddenLayers[1].Neurons;

    /// <summary>Made on first use: loading the digits takes a moment.</summary>
    public TrainingSession Session => _session ??= new TrainingSession(Spec, Autoencoder.Data);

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

    public void Reset()
    {
        _session?.Dispose();
        _session = null;
    }

    public void Dispose() => _session?.Dispose();
}
