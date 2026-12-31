namespace NeuralNetworkLab.Memories;

/// <summary>A picture of 8 by 8 squares, each on or off, for a <see cref="HopfieldNetwork"/> to remember.</summary>
/// <param name="IsOwn">Whether the user drew it.</param>
public sealed record Shape(string Name, IReadOnlyList<bool> Squares, bool IsOwn = false)
{
    public const int Side = 8;
    public const int Count = Side * Side;

    /// <summary>
    /// The ones to choose from. The first few are easy to tell apart, the letters after them are more alike, and the last
    /// few agree with each other in about half their squares, which suits the network best.
    /// </summary>
    public static readonly IReadOnlyList<Shape> All =
    [
        From("X", "##....## ###..### .######. ..####.. ..####.. .######. ###..### ##....##"),
        From("T", "######## ######## ...##... ...##... ...##... ...##... ...##... ...##..."),
        From("L", "##...... ##...... ##...... ##...... ##...... ##...... ######## ########"),
        From("Heart", ".##..##. ######## ######## ######## .######. ..####.. ...##... ........"),
        From("H", "##....## ##....## ##....## ######## ######## ##....## ##....## ##....##"),
        From("Z", "######## ######## ....###. ...###.. ..###... .###.... ######## ########"),
        From("Face", "........ .##..##. .##..##. ........ ........ ##....## .######. ..####.."),
        From("Frame", "######## ######## ##....## ##....## ##....## ##....## ######## ########"),
        From("Cross", "...##... ...##... ...##... ######## ######## ...##... ...##... ...##..."),
        From("Rows", "######## ........ ######## ........ ######## ........ ######## ........"),
        From("Columns", "##..##.. ##..##.. ##..##.. ##..##.. ##..##.. ##..##.. ##..##.. ##..##.."),
        From("Checks", "##..##.. ##..##.. ..##..## ..##..## ##..##.. ##..##.. ..##..## ..##..##")
    ];

    public static Shape Get(string name) => All.First(s => s.Name == name);

    private static Shape From(string name, string rows) => new(name, rows.Where(c => c != ' ').Select(c => c == '#').ToArray());
}
