using System.Globalization;

namespace NeuralNetworkLab.Drawing;

/// <summary>Numbers as text: for SVG and CSS (always with a point, whatever the computer's language), and for people.</summary>
public static class Svg
{
    public static string N(double value) => value.ToString("0.##", CultureInfo.InvariantCulture);

    public static string Percent(double share) => (share * 100).ToString("0.##", CultureInfo.InvariantCulture) + "%";

    /// <summary>A number at a readable length: 0.0123, 1.23, 123, 1.2e-7.</summary>
    public static string Short(double value) => Math.Abs(value) switch
    {
        _ when double.IsNaN(value) => "not a number",
        _ when double.IsInfinity(value) => "infinite",
        0 => "0",
        < 0.0001 or >= 100000 => value.ToString("0.#e0", CultureInfo.InvariantCulture),
        < 0.1 => value.ToString("0.####", CultureInfo.InvariantCulture),
        < 100 => value.ToString("0.###", CultureInfo.InvariantCulture),
        _ => value.ToString("0", CultureInfo.InvariantCulture)
    };
}
