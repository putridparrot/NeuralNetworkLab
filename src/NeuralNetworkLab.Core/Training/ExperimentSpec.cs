using System.Text.Json;
using System.Text.Json.Serialization;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;

namespace NeuralNetworkLab.Training;

/// <summary>Everything that defines an experiment: the problem, the network and how it's trained. Saved as JSON.</summary>
public sealed record ExperimentSpec
{
    public const int MaxHiddenLayers = 6;
    public const int MaxNeurons = 16;

    public ProblemKind Problem { get; init; } = ProblemKind.Circles;

    /// <summary>How many classes, for problems that can have more than two.</summary>
    public int Classes { get; init; } = 2;

    public int SampleCount { get; init; } = 240;
    public float Noise { get; init; } = 0.04f;

    /// <summary>The share of the points held back to test on.</summary>
    public float TestShare { get; init; } = 0.3f;

    public int DataSeed { get; init; } = 1;
    public TableData Table { get; init; } = TableData.Default;

    public IReadOnlyList<InputFeature> Features { get; init; } = [InputFeature.X1, InputFeature.X2];

    public IReadOnlyList<LayerSpec> HiddenLayers { get; init; } =
        [new LayerSpec(6, ActivationKind.Tanh), new LayerSpec(4, ActivationKind.Tanh)];

    public ActivationKind OutputActivation { get; init; } = ActivationKind.Sigmoid;
    public LossKind Loss { get; init; } = LossKind.BinaryCrossEntropy;
    public InitialiserKind Initialiser { get; init; } = InitialiserKind.Xavier;
    public int Seed { get; init; } = 1;

    // the rest can change while the network trains
    public OptimiserKind Optimiser { get; init; } = OptimiserKind.Adam;
    public float LearningRate { get; init; } = 0.01f;
    public int BatchSize { get; init; } = 16;
    public float L1 { get; init; }
    public float L2 { get; init; }
    public float Dropout { get; init; }

    [JsonIgnore]
    public ProblemGroup Group => Datasets.Problem.Group(Problem);

    [JsonIgnore]
    public int EffectiveClasses => Datasets.Problem.HasClasses(Problem) ? Classes : 2;

    [JsonIgnore]
    public bool IsClassification => Group is ProblemGroup.Classification or ProblemGroup.Gate || (Group == ProblemGroup.Table && Table.IsYesNo);

    /// <summary>
    /// Two classes need only one output ("how likely is it blue?"), unless Softmax is chosen, which gives each its own.
    /// </summary>
    [JsonIgnore]
    public int OutputCount => Group switch
    {
        ProblemGroup.Curve => 1,
        ProblemGroup.Table => Table.OutputNames.Count,
        _ => EffectiveClasses == 2 && OutputActivation != ActivationKind.Softmax ? 1 : EffectiveClasses
    };

    [JsonIgnore]
    public int InputCount => Group == ProblemGroup.Table ? Table.InputNames.Count : Features.Count;

    [JsonIgnore]
    public IReadOnlyList<InputFeature> AvailableFeatures => Group switch
    {
        ProblemGroup.Curve => InputFeatures.ForCurve,
        ProblemGroup.Table => [],
        ProblemGroup.Gate when Problem == ProblemKind.GateNot => [InputFeature.X1],
        _ => InputFeatures.ForPlane
    };

    /// <summary>Output activations that make sense for the problem.</summary>
    [JsonIgnore]
    public IReadOnlyList<ActivationKind> AvailableOutputs => Group switch
    {
        ProblemGroup.Curve => [ActivationKind.Linear, ActivationKind.Tanh],
        ProblemGroup.Table when !Table.IsYesNo => [ActivationKind.Linear, ActivationKind.Tanh, ActivationKind.Sigmoid],
        // softmax says "exactly one of these": only for a table whose rows each have exactly one 1
        ProblemGroup.Table when Table.OutputNames.Count == 1 || Table.Rows.Any(r => r.Skip(Table.InputNames.Count).Sum() != 1) =>
            [ActivationKind.Sigmoid, ActivationKind.Tanh, ActivationKind.Linear],
        _ => [ActivationKind.Sigmoid, ActivationKind.Softmax, ActivationKind.Tanh, ActivationKind.Linear]
    };

    [JsonIgnore]
    public IReadOnlyList<LossKind> AvailableLosses => !IsClassification
        ? [LossKind.MeanSquaredError]
        : Enum.GetValues<LossKind>().Where(l => Losses.Loss.Fits(l, OutputActivation)).ToArray();

    /// <summary>
    /// The nearest experiment that can run: values in range, and features, output and loss that suit the problem.
    /// Every change goes through here, so the UI can offer any option in any order.
    /// </summary>
    public ExperimentSpec Normalised()
    {
        var spec = this with
        {
            Classes = Math.Clamp(Classes, 2, 4),
            SampleCount = Math.Clamp(SampleCount, 10, 2000),
            Noise = Math.Clamp(Noise, 0, 0.5f),
            TestShare = Math.Clamp(TestShare, 0, 0.9f),
            LearningRate = Math.Clamp(LearningRate, 0, 100),
            BatchSize = Math.Clamp(BatchSize, 1, 2000),
            L1 = Math.Clamp(L1, 0, 1),
            L2 = Math.Clamp(L2, 0, 1),
            Dropout = Math.Clamp(Dropout, 0, 0.9f),
            Table = Table is { IsValid: true } ? Table : TableData.Default,
            HiddenLayers = (HiddenLayers ?? []).Take(MaxHiddenLayers)
                .Select(l => new LayerSpec(Math.Max(1, l.Neurons), l.Activation == ActivationKind.Softmax ? ActivationKind.Tanh : l.Activation)).ToArray()
        };

        if (spec.Group != ProblemGroup.Table)
        {
            var features = spec.AvailableFeatures.Where((Features ?? []).Contains).ToArray();
            spec = spec with { Features = features.Length > 0 ? features : spec.AvailableFeatures.Take(spec.Group == ProblemGroup.Curve ? 1 : 2).ToArray() };
        }

        if (!spec.AvailableOutputs.Contains(spec.OutputActivation))
        {
            spec = spec with { OutputActivation = spec.AvailableOutputs[0] };
        }

        if (!spec.AvailableLosses.Contains(spec.Loss))
        {
            spec = spec with { Loss = spec.AvailableLosses[^1] }; // the cross-entropy where there is one
        }

        return spec;
    }

    /// <summary>
    /// The same experiment on another problem. A different kind of problem needs different inputs and answers, so those go
    /// back to the usual ones: a curve has only x, and carrying that over to a 2D problem would make it impossible to solve.
    /// </summary>
    public ExperimentSpec WithProblem(ProblemKind problem)
    {
        var spec = this with { Problem = problem };
        static bool IsPlane(ExperimentSpec s) => s.Group is ProblemGroup.Classification or ProblemGroup.Gate;
        if (Group != spec.Group && !(IsPlane(this) && IsPlane(spec)))
        {
            spec = spec with { Features = [InputFeature.X1, InputFeature.X2], OutputActivation = spec.AvailableOutputs[0] };
            spec = spec with { Loss = spec.AvailableLosses[^1] };
        }
        else if (Problem == ProblemKind.GateNot && problem != ProblemKind.GateNot)
        {
            spec = spec with { Features = [InputFeature.X1, InputFeature.X2] }; // NOT has only one
        }

        return spec.Normalised();
    }

    /// <summary>Whether going from this to <paramref name="other"/> needs a new network or data, or can apply mid-run.</summary>
    public bool NeedsRestart(ExperimentSpec other) => Structure(this) != Structure(other);

    // everything but the live settings, as text: records with lists inside don't compare by value
    private static string Structure(ExperimentSpec s) =>
        (s with { Optimiser = default, LearningRate = 0, BatchSize = 0, L1 = 0, L2 = 0, Dropout = 0 }).ToJson();

    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true, Converters = { new JsonStringEnumConverter() } };

    public string ToJson() => JsonSerializer.Serialize(this, Json);

    /// <exception cref="JsonException">The text isn't an experiment.</exception>
    public static ExperimentSpec FromJson(string json) =>
        (JsonSerializer.Deserialize<ExperimentSpec>(json, Json) ?? throw new JsonException("The file is empty.")).Normalised();

    /// <summary>The settings that differ, in words: "Learning rate 0.01 → 0.1".</summary>
    public IReadOnlyList<string> DifferencesFrom(ExperimentSpec other)
    {
        var mine = Describe();
        return other.Describe().Zip(mine).Where(p => p.First.Value != p.Second.Value)
            .Select(p => $"{p.First.Name}: {p.First.Value} → {p.Second.Value}").ToArray();
    }

    private (string Name, string Value)[] Describe() =>
    [
        ("Problem", Datasets.Problem.Name(Problem) + (Datasets.Problem.HasClasses(Problem) ? $" ({Classes} classes)" : "")),
        ("Points", Datasets.Problem.IsGenerated(Problem) ? $"{SampleCount}" : "all"),
        ("Noise", Datasets.Problem.IsGenerated(Problem) ? $"{Noise:0.###}" : "none"),
        ("Test share", Datasets.Problem.IsGenerated(Problem) ? $"{TestShare:P0}" : "none"),
        ("Data seed", $"{DataSeed}"),
        ("Inputs", Group == ProblemGroup.Table ? string.Join(", ", Table.InputNames) : string.Join(", ", Features.Select(f => InputFeatures.Name(f, Group == ProblemGroup.Curve)))),
        ("Hidden layers", HiddenLayers.Count == 0 ? "none" : string.Join(", ", HiddenLayers.Select(l => $"{l.Neurons} {Activations.Activation.Name(l.Activation)}"))),
        ("Output", Activations.Activation.Name(OutputActivation)),
        ("Loss", Losses.Loss.Name(Loss)),
        ("Starting weights", Initialisers.Initialiser.Name(Initialiser)),
        ("Seed", $"{Seed}"),
        ("Optimiser", Optimisers.Optimiser.Name(Optimiser)),
        ("Learning rate", $"{LearningRate:0.#####}"),
        ("Batch size", $"{BatchSize}"),
        ("L1", $"{L1:0.#####}"),
        ("L2", $"{L2:0.#####}"),
        ("Dropout", $"{Dropout:P0}")
    ];

    public DenseNetwork CreateNetwork() => DenseNetwork.Create(InputCount, HiddenLayers, OutputCount, OutputActivation, Initialiser, Seed);
}
