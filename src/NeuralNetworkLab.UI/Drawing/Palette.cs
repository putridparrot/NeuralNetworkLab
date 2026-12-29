namespace NeuralNetworkLab.Drawing;

/// <summary>
/// The colours of the pictures drawn in C#, matching the --nl-* variables in app.css. Orange to blue through grey, for
/// anything that runs from negative to positive or from one class to the other: a pair that most colour-blind people can tell apart.
/// </summary>
public static class Palette
{
    private const int Levels = 15; // odd, so there's an exact middle

    private static readonly int[] LightClasses = [0xf47230, 0x257de0, 0x00b894, 0xee7fac];
    private static readonly int[] DarkClasses = [0xe76624, 0x338ced, 0x00a888, 0xe24d8b];
    private static readonly int[] LightLevels = MakeLevels(false);
    private static readonly int[] DarkLevels = MakeLevels(true);

    public static int Class(int index, bool dark) => (dark ? DarkClasses : LightClasses)[index];

    /// <summary>The neutral middle, meaning nothing either way.</summary>
    public static int Middle(bool dark) => dark ? 0x383838 : 0xefefef;

    /// <summary>-1 is orange, 0 neutral, 1 blue.</summary>
    public static int Diverging(float value, bool dark) =>
        float.IsNaN(value) ? Middle(dark) : Blend(Middle(dark), Class(value < 0 ? 0 : 1, dark), MathF.Min(1, MathF.Abs(value)));

    /// <summary>The same scale in <see cref="Levels"/> steps, for <see cref="Bitmap.FromLevels"/>.</summary>
    public static ReadOnlySpan<int> DivergingLevels(bool dark) => dark ? DarkLevels : LightLevels;

    public static byte Level(float value) =>
        (byte)(float.IsNaN(value) ? Levels / 2 : (int)MathF.Round((Math.Clamp(value, -1, 1) + 1) / 2 * (Levels - 1)));

    public static int Blend(int from, int to, float share)
    {
        static int Part(int from, int to, float share, int shift) =>
            (int)MathF.Round(((from >> shift) & 255) + share * (((to >> shift) & 255) - ((from >> shift) & 255))) << shift;
        return Part(from, to, share, 0) | Part(from, to, share, 8) | Part(from, to, share, 16);
    }

    public static string Css(int colour) => $"#{colour:x6}";

    private static int[] MakeLevels(bool dark) =>
        Enumerable.Range(0, Levels).Select(i => Diverging(2f * i / (Levels - 1) - 1, dark)).ToArray();
}
