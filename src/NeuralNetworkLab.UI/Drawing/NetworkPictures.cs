using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Drawing;

/// <summary>Pictures of what a network does all over its input space.</summary>
/// <param name="Output">The answer at every point (2D problems).</param>
/// <param name="Curve">The answer along the line (curve problems).</param>
/// <param name="Neurons">What each neuron responds to, by layer.</param>
/// <param name="Inputs">What each input looks like.</param>
public sealed record NetworkPictures(string? Output, IReadOnlyList<(float X, float Y)> Curve, string[][] Neurons, string[] Inputs)
{
    private const int OutputSize = 60; // squared, it's the 3,600 places that the lesson and concept about the picture mention
    private const int NeuronSize = 18;
    private const int CurvePoints = 121;

    public static readonly NetworkPictures None = new(null, [], [], []);

    /// <summary>Works them out. Takes a few milliseconds, so not on the UI thread; <paramref name="snapshot"/> isn't changed.</summary>
    public static NetworkPictures Draw(TrainingSnapshot snapshot, ExperimentSpec spec, Dataset data, bool dark)
    {
        if (data.View is ProblemView.Table or ProblemView.Csv or ProblemView.Series)
        {
            return None;
        }

        var network = snapshot.Network.Clone(); // a pass writes to the network's own arrays
        var (neurons, inputs) = DrawNeurons(network, spec, data, dark);
        if (data.View == ProblemView.Curve)
        {
            var curve = Enumerable.Range(0, CurvePoints).Select(i =>
            {
                var x = 2f * i / (CurvePoints - 1) - 1;
                return (x, network.Forward(InputFeatures.Values(spec.Features, x, 0))[0]);
            }).ToArray();
            return new NetworkPictures(null, curve, neurons, inputs);
        }

        var pixels = new int[OutputSize * OutputSize];
        for (var i = 0; i < pixels.Length; i++)
        {
            var (x, y) = Point(i, OutputSize, data);
            pixels[i] = AnswerColour(network.Forward(InputFeatures.Values(spec.Features, x, y)), dark);
        }

        return new NetworkPictures(Bitmap.FromPixels(OutputSize, OutputSize, pixels), [], neurons, inputs);
    }

    /// <summary>One output: orange at 0, blue at 1. Several: the likeliest class's colour, paler when it's unsure.</summary>
    private static int AnswerColour(float[] output, bool dark)
    {
        const float strength = 0.75f; // so the points show up against it
        if (output.Length == 1)
        {
            return Palette.Diverging(Math.Clamp(2 * output[0] - 1, -1, 1) * strength, dark);
        }

        var best = Dataset.Largest(output);
        var chance = 1f / output.Length;
        var certainty = float.IsNaN(output[best]) ? 0 : Math.Clamp((output[best] - chance) / (1 - chance), 0, 1);
        return Palette.Blend(Palette.Middle(dark), Palette.Class(best, dark), certainty * strength);
    }

    private static (string[][] Neurons, string[] Inputs) DrawNeurons(DenseNetwork network, ExperimentSpec spec, Dataset data, bool dark)
    {
        const int count = NeuronSize * NeuronSize;
        var inputs = spec.Features.Select(_ => new float[count]).ToArray();
        var neurons = network.Layers.Select(l => Enumerable.Range(0, l.NeuronCount).Select(_ => new float[count]).ToArray()).ToArray();
        for (var i = 0; i < count; i++)
        {
            var (x, y) = Point(i, NeuronSize, data);
            var values = InputFeatures.Values(spec.Features, x, data.View == ProblemView.Curve ? 0 : y);
            network.Forward(values);
            for (var n = 0; n < values.Length; n++)
            {
                inputs[n][i] = values[n];
            }

            for (var l = 0; l < neurons.Length; l++)
            {
                for (var n = 0; n < neurons[l].Length; n++)
                {
                    neurons[l][n][i] = network.Layers[l].Outputs[n];
                }
            }
        }

        return (neurons.Select((layer, l) => layer.Select(v => Thumbnail(v, network.Layers[l].Skips ? ActivationKind.Linear : network.Layers[l].Activation, dark)).ToArray()).ToArray(),
            inputs.Select(v => Thumbnail(v, ActivationKind.Linear, dark)).ToArray());
    }

    private static string Thumbnail(float[] values, ActivationKind activation, bool dark)
    {
        // Sigmoid and Softmax run from 0 to 1, so their middle is a half. The rest, and any with a skip added, are scaled to their largest value.
        var isShare = activation is ActivationKind.Sigmoid or ActivationKind.Softmax;
        var size = isShare ? 1 : MathF.Max(1e-6f, values.Max(MathF.Abs));
        var levels = new byte[values.Length];
        for (var i = 0; i < values.Length; i++)
        {
            levels[i] = Palette.Level(isShare ? 2 * values[i] - 1 : values[i] / size);
        }

        return Bitmap.FromLevels(NeuronSize, NeuronSize, levels, Palette.DivergingLevels(dark));
    }

    private static (float X, float Y) Point(int pixel, int size, Dataset data)
    {
        var range = data.Max - data.Min;
        return (data.Min + range * (pixel % size + 0.5f) / size, data.Max - range * (pixel / size + 0.5f) / size);
    }
}
