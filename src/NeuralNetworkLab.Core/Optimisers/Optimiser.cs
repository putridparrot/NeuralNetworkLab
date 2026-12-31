using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Optimisers;

public enum OptimiserKind
{
    Sgd,
    Momentum,
    RmsProp,
    Adam
}

/// <summary>Decides how far to move each parameter, given its gradient.</summary>
public abstract class Optimiser
{
    public abstract void Update(IReadOnlyList<Parameter> parameters, float learningRate);

    /// <summary>What it remembers between steps, each with an array per parameter. None if it hasn't taken a step, or doesn't remember anything.</summary>
    public virtual IReadOnlyList<float[][]> Memories => [];

    /// <summary>How many steps it has taken, if that makes a difference to it.</summary>
    public virtual int Steps => 0;

    /// <summary>Carries on from what <see cref="Memories"/> and <see cref="Steps"/> gave.</summary>
    /// <exception cref="InvalidDataException">Another kind of optimiser gave them.</exception>
    public void Restore(int steps, IReadOnlyList<float[][]> memories)
    {
        if (steps < 0 || !TryRestore(steps, memories))
        {
            throw new InvalidDataException("What the optimiser remembered doesn't suit it.");
        }
    }

    protected virtual bool TryRestore(int steps, IReadOnlyList<float[][]> memories) => memories.Count == 0;

    public static Optimiser Create(OptimiserKind kind) => kind switch
    {
        OptimiserKind.Sgd => new Sgd(),
        OptimiserKind.Momentum => new Momentum(),
        OptimiserKind.RmsProp => new RmsProp(),
        _ => new Adam()
    };

    public static string Name(OptimiserKind kind) => kind switch
    {
        OptimiserKind.Sgd => "SGD",
        OptimiserKind.RmsProp => "RMSProp",
        _ => kind.ToString()
    };

    /// <summary>One zeroed array per parameter, made the first time it's needed: what the optimiser remembers between steps.</summary>
    protected static float[][] Memory(ref float[][]? memory, IReadOnlyList<Parameter> parameters) =>
        memory ??= parameters.Select(p => new float[p.Count]).ToArray();
}

/// <summary>Plain gradient descent: a step straight downhill.</summary>
public sealed class Sgd : Optimiser
{
    public override void Update(IReadOnlyList<Parameter> parameters, float learningRate)
    {
        foreach (var p in parameters)
        {
            for (var i = 0; i < p.Count; i++)
            {
                p.Values[i] -= learningRate * p.Gradients[i];
            }
        }
    }
}

/// <summary>Gradient descent with inertia: steps build up speed in a direction that keeps being downhill.</summary>
public sealed class Momentum : Optimiser
{
    private const float Keep = 0.9f;
    private float[][]? _velocity;

    public override IReadOnlyList<float[][]> Memories => _velocity is null ? [] : [_velocity];

    protected override bool TryRestore(int steps, IReadOnlyList<float[][]> memories)
    {
        _velocity = memories.Count == 1 ? memories[0] : null;
        return _velocity is not null;
    }

    public override void Update(IReadOnlyList<Parameter> parameters, float learningRate)
    {
        var velocity = Memory(ref _velocity, parameters);
        for (var k = 0; k < parameters.Count; k++)
        {
            var p = parameters[k];
            for (var i = 0; i < p.Count; i++)
            {
                velocity[k][i] = Keep * velocity[k][i] + p.Gradients[i];
                p.Values[i] -= learningRate * velocity[k][i];
            }
        }
    }
}

/// <summary>Gives each parameter its own step size, by dividing by how big its gradients have been lately.</summary>
public sealed class RmsProp : Optimiser
{
    private const float Keep = 0.9f;
    private float[][]? _squares;

    public override IReadOnlyList<float[][]> Memories => _squares is null ? [] : [_squares];

    protected override bool TryRestore(int steps, IReadOnlyList<float[][]> memories)
    {
        _squares = memories.Count == 1 ? memories[0] : null;
        return _squares is not null;
    }

    public override void Update(IReadOnlyList<Parameter> parameters, float learningRate)
    {
        var squares = Memory(ref _squares, parameters);
        for (var k = 0; k < parameters.Count; k++)
        {
            var p = parameters[k];
            for (var i = 0; i < p.Count; i++)
            {
                var g = p.Gradients[i];
                squares[k][i] = Keep * squares[k][i] + (1 - Keep) * g * g;
                p.Values[i] -= learningRate * g / (MathF.Sqrt(squares[k][i]) + 1e-7f);
            }
        }
    }
}

/// <summary>Momentum and RMSProp together, corrected for both starting at zero.</summary>
public sealed class Adam : Optimiser
{
    private const float KeepMean = 0.9f;
    private const float KeepSquare = 0.999f;
    private float[][]? _means;
    private float[][]? _squares;
    private int _steps;

    public override IReadOnlyList<float[][]> Memories => _means is null || _squares is null ? [] : [_means, _squares];
    public override int Steps => _steps;

    protected override bool TryRestore(int steps, IReadOnlyList<float[][]> memories)
    {
        if (memories.Count != 2 || steps == 0)
        {
            return false;
        }

        (_steps, _means, _squares) = (steps, memories[0], memories[1]);
        return true;
    }

    public override void Update(IReadOnlyList<Parameter> parameters, float learningRate)
    {
        var means = Memory(ref _means, parameters);
        var squares = Memory(ref _squares, parameters);
        _steps++;
        var meanCorrection = 1 - MathF.Pow(KeepMean, _steps);
        var squareCorrection = 1 - MathF.Pow(KeepSquare, _steps);

        for (var k = 0; k < parameters.Count; k++)
        {
            var p = parameters[k];
            float[] mean = means[k], square = squares[k];
            for (var i = 0; i < p.Count; i++)
            {
                var g = p.Gradients[i];
                mean[i] = KeepMean * mean[i] + (1 - KeepMean) * g;
                square[i] = KeepSquare * square[i] + (1 - KeepSquare) * g * g;
                p.Values[i] -= learningRate * (mean[i] / meanCorrection) / (MathF.Sqrt(square[i] / squareCorrection) + 1e-7f);
            }
        }
    }
}
