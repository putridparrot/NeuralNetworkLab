namespace NeuralNetworkLab.Datasets;

public enum ProblemKind
{
    Circles,
    Xor,
    Blobs,
    Spirals,
    Moons,
    Sine,
    Step,
    Polynomial,
    NoisyLine,
    GateAnd,
    GateOr,
    GateXor,
    GateNand,
    Table
}

public enum ProblemGroup
{
    Classification,
    Curve,
    Gate,
    Table
}

public static class Problem
{
    public static ProblemGroup Group(ProblemKind kind) => kind switch
    {
        <= ProblemKind.Moons => ProblemGroup.Classification,
        <= ProblemKind.NoisyLine => ProblemGroup.Curve,
        <= ProblemKind.GateNand => ProblemGroup.Gate,
        _ => ProblemGroup.Table
    };

    public static string GroupName(ProblemGroup group) => group switch
    {
        ProblemGroup.Classification => "Sort points into groups",
        ProblemGroup.Curve => "Fit a curve",
        ProblemGroup.Gate => "Logic gates",
        _ => "Your own"
    };

    public static string Name(ProblemKind kind) => kind switch
    {
        ProblemKind.Circles => "Circle in a ring",
        ProblemKind.Xor => "XOR quadrants",
        ProblemKind.Moons => "Two moons",
        ProblemKind.Sine => "Sine wave",
        ProblemKind.NoisyLine => "Straight line",
        ProblemKind.GateAnd => "AND",
        ProblemKind.GateOr => "OR",
        ProblemKind.GateXor => "XOR",
        ProblemKind.GateNand => "NAND",
        ProblemKind.Table => "Table you type in",
        _ => kind.ToString()
    };

    /// <summary>Problems that can have more than two classes.</summary>
    public static bool HasClasses(ProblemKind kind) => kind is ProblemKind.Blobs or ProblemKind.Spirals;

    /// <summary>Problems made from random points (so noise, sample count and a test set mean something).</summary>
    public static bool IsGenerated(ProblemKind kind) => Group(kind) is ProblemGroup.Classification or ProblemGroup.Curve;
}
