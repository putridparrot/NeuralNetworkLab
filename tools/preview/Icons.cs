using System.Text;

namespace NeuralNetworkLab.Preview;

/// <summary>Makes appicon.ico (Windows) and appicon.png (elsewhere) from the SVGs beside them: dotnet run -- --icons &lt;folder&gt;.</summary>
internal static class Icons
{
    private static readonly int[] Sizes = [16, 20, 24, 32, 48, 64, 128, 256];

    public static async Task MakeAsync(string folder, int browserPort)
    {
        using var browser = Shots.StartBrowser(browserPort);
        try
        {
            await using var cdp = await Cdp.ConnectAsync(browserPort, TimeSpan.FromSeconds(30));
            await cdp.SendAsync("Emulation.setDefaultBackgroundColorOverride", new { color = new { r = 0, g = 0, b = 0, a = 0 } });
            var pictures = new List<byte[]>();
            foreach (var size in Sizes)
            {
                var svg = await File.ReadAllTextAsync(Path.Combine(folder, size <= 32 ? "appicon-small.svg" : "appicon.svg"));
                pictures.Add(await DrawAsync(cdp, svg, size));
            }

            await File.WriteAllBytesAsync(Path.Combine(folder, "appicon.ico"), Ico(pictures));
            await File.WriteAllBytesAsync(Path.Combine(folder, "appicon.png"), await DrawAsync(cdp, await File.ReadAllTextAsync(Path.Combine(folder, "appicon.svg")), 512));
        }
        finally
        {
            browser.Kill(entireProcessTree: true);
        }
    }

    private static async Task<byte[]> DrawAsync(Cdp cdp, string svg, int size)
    {
        var source = "data:image/svg+xml;base64," + Convert.ToBase64String(Encoding.UTF8.GetBytes(svg));
        await cdp.EvalAsync($"document.body.style.margin = 0, document.body.innerHTML = '<img style=\"display:block\" width={size} height={size} src=\"{source}\">', document.images[0].decode()");
        var picture = await cdp.SendAsync("Page.captureScreenshot", new { format = "png", clip = new { x = 0, y = 0, width = size, height = size, scale = 1 } });
        return picture.GetProperty("data").GetBytesFromBase64();
    }

    /// <summary>An .ico is a list of sizes and offsets, then the PNGs one after another.</summary>
    private static byte[] Ico(IReadOnlyList<byte[]> pictures)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write((ushort)0);
        writer.Write((ushort)1); // an icon, not a cursor
        writer.Write((ushort)pictures.Count);
        var offset = 6 + 16 * pictures.Count;
        for (var i = 0; i < pictures.Count; i++)
        {
            var side = (byte)(Sizes[i] == 256 ? 0 : Sizes[i]); // 0 means 256
            writer.Write([side, side, 0, 0]);
            writer.Write((ushort)1);
            writer.Write((ushort)32); // bits per pixel
            writer.Write(pictures[i].Length);
            writer.Write(offset);
            offset += pictures[i].Length;
        }

        foreach (var picture in pictures)
        {
            writer.Write(picture);
        }

        writer.Flush();
        return stream.ToArray();
    }
}
