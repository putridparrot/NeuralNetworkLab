using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Language;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Core.Tests;

/// <summary>
/// Backpropagation against the definition of a gradient: nudge each parameter and see how the loss really changes.
/// </summary>
public class GradientTests
{
    private const float Nudge = 5e-3f;

    public static TheoryData<ActivationKind> HiddenActivations => new(Activation.Hidden);

    [Theory]
    [MemberData(nameof(HiddenActivations))]
    public void HiddenActivationGradientsAreRight(ActivationKind activation) =>
        CheckDense(activation, ActivationKind.Linear, LossKind.MeanSquaredError, [0.3f, -0.8f]);

    [Theory]
    [InlineData(ActivationKind.Linear, LossKind.MeanSquaredError)]
    [InlineData(ActivationKind.Tanh, LossKind.MeanSquaredError)]
    [InlineData(ActivationKind.Sigmoid, LossKind.MeanSquaredError)]
    [InlineData(ActivationKind.Softmax, LossKind.MeanSquaredError)]
    [InlineData(ActivationKind.Sigmoid, LossKind.BinaryCrossEntropy)]
    [InlineData(ActivationKind.Softmax, LossKind.CategoricalCrossEntropy)]
    public void OutputAndLossGradientsAreRight(ActivationKind output, LossKind loss) =>
        CheckDense(ActivationKind.Tanh, output, loss, [0, 1, 0]);

    private static void CheckDense(ActivationKind hidden, ActivationKind output, LossKind loss, float[] target)
    {
        var network = DenseNetwork.Create(3, [new LayerSpec(5, hidden), new LayerSpec(4, hidden)], target.Length, output, InitialiserKind.Xavier, 7);
        float[] inputs = [0.5f, -1.1f, 0.8f];
        network.ClearGradients();
        network.Forward(inputs);
        network.Backward(target, loss);
        CheckAll(network.Parameters, network.Parameters.Select(p => p.Gradients).ToArray(), () => Loss.Value(loss, network.Forward(inputs), target));
    }

    [Theory]
    [MemberData(nameof(HiddenActivations))]
    public void GradientsAreRightPastSkips(ActivationKind activation)
    {
        // the second and third hidden layers can skip; the fourth is another size, so it can't
        // (this seed keeps every sum well away from 0, where ReLU has a corner and no slope to compare with)
        var network = DenseNetwork.Create(4, [.. new[] { 4, 4, 4, 3 }.Select(n => new LayerSpec(n, activation))], 3, ActivationKind.Softmax, InitialiserKind.Xavier, 5, skips: true);
        Assert.Equal([false, true, true, false, false], network.Layers.Select(l => l.Skips));
        float[] inputs = [0.5f, -1.1f, 0.8f, 0.2f], target = [0, 1, 0];
        network.ClearGradients();
        network.Forward(inputs);
        network.Backward(target, LossKind.CategoricalCrossEntropy);
        double Wrongness() => Loss.Value(LossKind.CategoricalCrossEntropy, network.Forward(inputs), target);
        CheckAll(network.Parameters, network.Parameters.Select(p => p.Gradients).ToArray(), Wrongness);

        // and all the way to what went in
        network.Forward(inputs);
        var slopes = network.InputGradients([.. network.Output.Outputs.Zip(target, (said, right) => said - right)]);
        for (var i = 0; i < inputs.Length; i++)
        {
            var original = inputs[i];
            inputs[i] = original + Nudge;
            var up = Wrongness();
            inputs[i] = original - Nudge;
            var expected = (up - Wrongness()) / (2 * Nudge);
            inputs[i] = original;
            Assert.Equal(expected, slopes[i], 2e-3);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FilterGradientsAreRight(bool hidden)
    {
        var random = new Random(4);
        var picture = Enumerable.Range(0, 36).Select(_ => random.NextSingle() - 0.5f).ToArray();
        var network = DenseNetwork.Create(36, hidden ? [new LayerSpec(5, ActivationKind.Tanh)] : [], 3, ActivationKind.Softmax, InitialiserKind.He, 7, 3);
        network.ClearGradients();
        network.Forward(picture);
        network.Backward([0, 1, 0], LossKind.CategoricalCrossEntropy);
        Assert.Contains(network.Filters!.Outputs, o => o == 0); // ReLU and pooling both had something to do
        CheckAll(network.Parameters, network.Parameters.Select(p => p.Gradients).ToArray(), () => Loss.Value(LossKind.CategoricalCrossEntropy, network.Forward(picture), [0, 1, 0]));
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(6, 0)]
    [InlineData(5, 2)]
    public void MemoryGradientsAreRight(int steps, int others)
    {
        var random = new Random(4);
        var inputs = Enumerable.Range(0, steps + others).Select(_ => 2 * random.NextSingle() - 1).ToArray();
        var network = DenseNetwork.Create(steps + others, [new LayerSpec(4, ActivationKind.Tanh)], 2, ActivationKind.Linear, InitialiserKind.Xavier, 7, memory: 3, steps: steps);
        network.ClearGradients();
        network.Forward(inputs);
        network.Backward([0.7f, -0.4f], LossKind.MeanSquaredError);
        Assert.Equal(7, network.Parameters.Count);
        CheckAll(network.Parameters, network.Parameters.Select(p => p.Gradients).ToArray(), () => Loss.Value(LossKind.MeanSquaredError, network.Forward(inputs), [0.7f, -0.4f]));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 2)]
    public void TinyGptGradientsAreRight(int heads, int blocks)
    {
        var model = TinyGpt.Create(new GptShape(6, 8, heads, blocks), 5, 3);
        // the starting embeddings are small next to the nudge, which layer normalisation would turn into a curve
        foreach (var embedding in model.Parameters.Take(2))
        {
            for (var i = 0; i < embedding.Count; i++)
            {
                embedding.Values[i] *= 12;
            }
        }

        int[] tokens = [0, 3, 1, 4, 2, 0], answers = [3, 1, 4, 2, 0, 1];
        var pass = model.Forward(tokens);
        pass.Scores.CrossEntropy(answers).Backward();
        CheckAll(model.Parameters, pass.Leaves.Select(l => l.Gradients).ToArray(), () => model.Forward(tokens).Scores.CrossEntropy(answers).Values[0]);
    }

    [Fact]
    public void WordGradientsAreRight()
    {
        var network = WordNetwork.Create(6, 3);
        int[] around = [4, 0, 2, 4]; // the same word twice, so its blame has to be added up
        network.ClearGradients();
        network.Guess(around);
        network.Learn(around, 1);
        CheckAll(network.Parameters, network.Parameters.Select(p => p.Gradients).ToArray(), () => -Math.Log(network.Guess(around)[1]));
    }

    private static void CheckAll(IReadOnlyList<Parameter> parameters, IReadOnlyList<float[]> gradients, Func<double> loss)
    {
        for (var p = 0; p < parameters.Count; p++)
        {
            for (var i = 0; i < parameters[p].Count; i++)
            {
                var original = parameters[p].Values[i];
                parameters[p].Values[i] = original + Nudge;
                var up = loss();
                parameters[p].Values[i] = original - Nudge;
                var down = loss();
                parameters[p].Values[i] = original;

                var expected = (up - down) / (2 * Nudge);
                Assert.True(Math.Abs(expected - gradients[p][i]) < 2e-3 + 0.02 * Math.Abs(expected),
                    $"{parameters[p].Name}[{i}]: nudging says {expected:0.00000}, backpropagation says {gradients[p][i]:0.00000}");
            }
        }
    }
}
