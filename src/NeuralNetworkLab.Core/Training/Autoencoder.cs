using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Training;

/// <summary>
/// An ordinary network whose right answer is its own input: it has to give back the picture it was given. A layer in the
/// middle with only a few neurons makes that hard, because everything about the picture has to get through those few numbers.
/// Nobody tells it which digit is which.
/// </summary>
public static class Autoencoder
{
    /// <summary>Which layer has the few neurons: one squeezes on the way in, and one unpacks on the way out.</summary>
    private const int Middle = 1;

    private static readonly Lazy<Dataset> Pictures = new(() =>
    {
        var digits = DigitsDataset.Load();
        static Sample[] Same(IEnumerable<Sample> samples) => samples.Select(s => new Sample(s.Inputs, s.Inputs)).ToArray();
        return new Dataset(Same(digits.Train), Same(digits.Test), digits.InputNames, digits.InputNames, ProblemView.Table, false, false);
    });

    private static readonly Lazy<double> Average = new(() =>
    {
        var average = new float[DigitsDataset.Pixels];
        foreach (var sample in Data.Train)
        {
            for (var i = 0; i < average.Length; i++)
            {
                average[i] += sample.Inputs[i] / Data.Train.Count;
            }
        }

        return Data.Test.Average(s => Loss.Value(LossKind.MeanSquaredError, average, s.Target));
    });

    /// <summary>The digits, each with itself as the answer. In the same order as <see cref="DigitsDataset"/>.</summary>
    public static Dataset Data => Pictures.Value;

    /// <summary>The loss on the test digits for not learning: drawing the average of all the pictures every time.</summary>
    public static double AverageLoss => Average.Value;

    /// <param name="numbers">How many numbers each picture has to get through.</param>
    /// <param name="neurons">How many neurons there are in the layers either side.</param>
    public static ExperimentSpec Spec(int numbers = 2, int neurons = 48) => new()
    {
        // no bend in the middle, so the numbers there can be any size
        HiddenLayers = [new LayerSpec(neurons, ActivationKind.Tanh), new LayerSpec(numbers, ActivationKind.Linear), new LayerSpec(neurons, ActivationKind.Tanh)],
        OutputActivation = ActivationKind.Sigmoid,
        Loss = LossKind.MeanSquaredError,
        Initialiser = InitialiserKind.Xavier,
        LearningRate = 0.003f,
        BatchSize = 32
    };

    /// <summary>A picture as the few numbers in the middle.</summary>
    public static float[] Squeeze(DenseNetwork network, ReadOnlySpan<float> picture)
    {
        network.Forward(picture);
        return [.. network.Layers[Middle].Outputs];
    }

    /// <summary>The picture it draws from those numbers, whether or not they came from one.</summary>
    public static float[] Redraw(DenseNetwork network, ReadOnlySpan<float> numbers) => [.. network.ForwardFrom(Middle + 1, numbers)];
}
