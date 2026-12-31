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
    GateNot,
    GateAnd,
    GateOr,
    GateNand,
    GateNor,
    GateXor,
    GateXnor,
    Table,
    Csv,
    Forecast
}

public enum ProblemGroup
{
    Classification,
    Curve,
    Gate,
    Table,
    Csv,
    Forecast
}

public static class Problem
{
    public static ProblemGroup Group(ProblemKind kind) => kind switch
    {
        <= ProblemKind.Moons => ProblemGroup.Classification,
        <= ProblemKind.NoisyLine => ProblemGroup.Curve,
        <= ProblemKind.GateXnor => ProblemGroup.Gate,
        ProblemKind.Table => ProblemGroup.Table,
        ProblemKind.Csv => ProblemGroup.Csv,
        _ => ProblemGroup.Forecast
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
        ProblemKind.GateNot => "NOT",
        ProblemKind.GateAnd => "AND",
        ProblemKind.GateOr => "OR",
        ProblemKind.GateNand => "NAND",
        ProblemKind.GateNor => "NOR",
        ProblemKind.GateXor => "XOR",
        ProblemKind.GateXnor => "XNOR",
        ProblemKind.Table => "Table you type in",
        ProblemKind.Csv => "CSV file",
        ProblemKind.Forecast => "Forecast from a CSV file",
        _ => kind.ToString()
    };

    /// <summary>Problems that can have more than two classes.</summary>
    public static bool HasClasses(ProblemKind kind) => kind is ProblemKind.Blobs or ProblemKind.Spirals;

    /// <summary>Problems that one straight line solves, or as nearly as anything could, so a hidden layer isn't needed.</summary>
    public static bool IsStraight(ProblemKind kind) => kind is ProblemKind.NoisyLine or ProblemKind.Blobs
        or ProblemKind.GateNot or ProblemKind.GateAnd or ProblemKind.GateOr or ProblemKind.GateNand or ProblemKind.GateNor;

    /// <summary>Problems made from random points (so noise, sample count and a test set mean something).</summary>
    public static bool IsGenerated(ProblemKind kind) => Group(kind) is ProblemGroup.Classification or ProblemGroup.Curve;
}
