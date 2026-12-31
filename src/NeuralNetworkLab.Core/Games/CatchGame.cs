namespace NeuralNetworkLab.Games;

public enum CatchMove
{
    Left,
    Stay,
    Right
}

/// <summary>Where everything is.</summary>
/// <param name="Drift">Which way the ball moves as it falls: -1 left, 0 straight down, 1 right.</param>
/// <param name="Bat">The column the middle of the bat is in.</param>
public readonly record struct CatchState(int BallX, int BallY, int Drift, int Bat);

/// <summary>
/// A small game: a ball falls, bouncing off the walls, and the bat has to be under it when it lands. The only reward comes at
/// the very end, 1 for a catch and -1 for a miss, so the player isn't told which of its moves were good.
/// </summary>
public static class CatchGame
{
    public const int Width = 11;
    public const int Height = 10;

    /// <summary>How far the bat reaches either side of its middle.</summary>
    public const int Reach = 1;

    /// <summary>How many moves there are in a game.</summary>
    public const int Moves = Height - 1;

    public static readonly IReadOnlyList<string> InputNames = ["ball across", "ball down", "ball's drift", "bat"];
    public static readonly IReadOnlyList<string> MoveNames = ["Left", "Stay", "Right"];

    /// <summary>Every way a game can start. The bat can get to the ball in time from all of them.</summary>
    public static readonly IReadOnlyList<CatchState> Starts =
        (from ball in Enumerable.Range(0, Width) from drift in new[] { -1, 0, 1 } from bat in Enumerable.Range(Reach, Width - 2 * Reach) select new CatchState(ball, 0, drift, bat)).ToArray();

    /// <summary>The share of games caught by moving at random.</summary>
    public static double ByChance { get; } = Starts.Average(Chance);

    public static bool IsOver(CatchState state) => state.BallY == Height - 1;

    public static bool IsCaught(CatchState state) => IsOver(state) && Math.Abs(state.BallX - state.Bat) <= Reach;

    public static CatchState Next(CatchState state, CatchMove move)
    {
        var drift = state.BallX + state.Drift is >= 0 and < Width ? state.Drift : -state.Drift;
        return new CatchState(state.BallX + drift, state.BallY + 1, drift, Math.Clamp(state.Bat + (int)move - 1, Reach, Width - 1 - Reach));
    }

    /// <summary>What the player gets for arriving somewhere.</summary>
    public static float Reward(CatchState state) => !IsOver(state) ? 0 : IsCaught(state) ? 1 : -1;

    /// <summary>What the network sees, each from -1 to 1.</summary>
    public static float[] Inputs(CatchState state) =>
        [2f * state.BallX / (Width - 1) - 1, 2f * state.BallY / (Height - 1) - 1, state.Drift, 2f * state.Bat / (Width - 1) - 1];

    private static double Chance(CatchState state) =>
        IsOver(state) ? IsCaught(state) ? 1 : 0 : Enum.GetValues<CatchMove>().Average(m => Chance(Next(state, m)));
}
