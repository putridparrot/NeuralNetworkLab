using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>What the Digits page is working on.</summary>
public sealed class DigitsState : IDisposable
{
    private TrainingSession? _session;

    public ExperimentSpec Spec { get; private set; } = new()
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
    public TrainingSession Session => _session ??= new TrainingSession(Spec, DigitsDataset.Load());

    public bool IsRunning => _session?.IsRunning ?? false;

    public List<List<(float X, float Y)>> Strokes { get; } = [];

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

    public void Reset()
    {
        _session?.Dispose();
        _session = null;
    }

    public void Dispose() => _session?.Dispose();
}
