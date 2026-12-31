using System.Globalization;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;

namespace NeuralNetworkLab.Training;

/// <summary>A setting a sweep can try several values of.</summary>
public enum SweepKind
{
    LearningRate,
    Optimiser,
    BatchSize,
    HiddenLayers,
    Neurons,
    Activation,
    Initialiser,
    L2,
    Dropout,
    Points,
    Noise,
    Filters,
    Memory
}

/// <summary>One value to try, and the whole experiment with it in place.</summary>
public sealed record SweepValue(string Name, ExperimentSpec Spec);

public static class SweepSettings
{
    public static string Name(SweepKind kind) => kind switch
    {
        SweepKind.LearningRate => "Learning rate",
        SweepKind.BatchSize => "Batch size",
        SweepKind.HiddenLayers => "Hidden layers",
        SweepKind.Neurons => "Neurons in each layer",
        SweepKind.Initialiser => "Starting weights",
        SweepKind.Points => "Number of points",
        _ => kind.ToString()
    };

    /// <summary>The concept that explains it.</summary>
    public static string Concept(SweepKind kind) => kind switch
    {
        SweepKind.LearningRate => "learning-rate",
        SweepKind.Optimiser => "optimiser",
        SweepKind.BatchSize => "batch-size",
        SweepKind.HiddenLayers => "hidden-layer",
        SweepKind.Neurons => "neurons",
        SweepKind.Activation => "activation",
        SweepKind.Initialiser => "initialisation",
        SweepKind.L2 => "regularisation",
        SweepKind.Dropout => "dropout",
        SweepKind.Points => "samples",
        SweepKind.Filters => "filters",
        SweepKind.Memory => "recurrent",
        _ => "noise"
    };

    /// <summary>The settings that would make a difference to an experiment.</summary>
    /// <param name="spec">The experiment to start from.</param>
    /// <param name="ownData">Whether it learns from data of its own (the digits) rather than the problem in the spec.</param>
    public static IReadOnlyList<SweepKind> Kinds(ExperimentSpec spec, bool ownData) => Enum.GetValues<SweepKind>().Where(k => k switch
    {
        SweepKind.Neurons or SweepKind.Activation or SweepKind.Dropout => spec.HiddenLayers.Count > 0,
        SweepKind.Points or SweepKind.Noise => !ownData && Problem.IsGenerated(spec.Problem),
        SweepKind.Filters => ownData,
        SweepKind.Memory => !ownData && spec.Group == ProblemGroup.Forecast,
        _ => true
    }).ToArray();

    /// <summary>The values on offer. The experiment's own is always one of them, except for the shape of uneven layers.</summary>
    public static IReadOnlyList<SweepValue> Values(SweepKind kind, ExperimentSpec spec, bool ownData)
    {
        var first = spec.HiddenLayers.Count > 0 ? spec.HiddenLayers[0] : new LayerSpec(4, spec.Initialiser == InitialiserKind.He ? ActivationKind.ReLU : ActivationKind.Tanh);
        return kind switch
        {
            SweepKind.LearningRate => Numbers([0.0001f, 0.0003f, 0.001f, 0.003f, 0.01f, 0.03f, 0.1f, 0.3f, 1], spec.LearningRate, v => spec with { LearningRate = v }),
            SweepKind.BatchSize => Numbers([1, 4, 8, 16, 32, 64, 128], spec.BatchSize, v => spec with { BatchSize = (int)v }),
            SweepKind.L2 => Numbers([0, 0.0003f, 0.001f, 0.003f, 0.01f, 0.03f], spec.L2, v => spec with { L2 = v }, "Off"),
            SweepKind.Dropout => Numbers([0, 0.1f, 0.2f, 0.3f, 0.5f], spec.Dropout, v => spec with { Dropout = v }, "Off"),
            SweepKind.Points => Numbers([40, 80, 160, 320, 600], spec.SampleCount, v => spec with { SampleCount = (int)v }),
            SweepKind.Noise => Numbers([0, 0.04f, 0.1f, 0.2f, 0.3f], spec.Noise, v => spec with { Noise = v }, "None"),
            SweepKind.Filters => Numbers([0, 4, 8, 16], spec.Filters, v => spec with { Filters = (int)v }, "Off"),
            SweepKind.Memory => Numbers([0, 4, 8, 16], spec.Memory, v => spec with { Memory = (int)v }, "Off"),
            SweepKind.HiddenLayers => Enumerable.Range(0, 5).Select(n => new SweepValue(
                n == 0 ? "None" : $"{n} of {first.Neurons}", spec with { HiddenLayers = Enumerable.Repeat(first, n).ToArray() })).ToArray(),
            SweepKind.Neurons => Numbers(ownData ? [4, 8, 16, 24, 32, 64] : [1, 2, 4, 6, 8, 16], first.Neurons,
                v => spec with { HiddenLayers = spec.HiddenLayers.Select(l => l with { Neurons = (int)v }).ToArray() }),
            SweepKind.Activation => Activation.Hidden.Select(a => new SweepValue(Activation.Name(a),
                spec with { HiddenLayers = spec.HiddenLayers.Select(l => l with { Activation = a }).ToArray() })).ToArray(),
            SweepKind.Initialiser => Enum.GetValues<InitialiserKind>().Select(i => new SweepValue(Initialiser.Name(i), spec with { Initialiser = i })).ToArray(),
            _ => Enum.GetValues<OptimiserKind>().Select(o => new SweepValue(Optimiser.Name(o), spec with { Optimiser = o })).ToArray()
        };
    }

    private static SweepValue[] Numbers(float[] usual, float current, Func<float, ExperimentSpec> with, string? zero = null) =>
        usual.Append(current).Distinct().Order()
            .Select(v => new SweepValue(v == 0 && zero is not null ? zero : v.ToString("0.#####", CultureInfo.InvariantCulture), with(v))).ToArray();
}
