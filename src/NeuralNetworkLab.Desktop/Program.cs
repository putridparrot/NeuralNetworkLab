using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components;
using NeuralNetworkLab.Services;
using Photino.Blazor;

namespace NeuralNetworkLab.Desktop;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        // serves _content/* from the static web assets manifest when running from a build output
        var builder = PhotinoBlazorAppBuilder.CreateDefault(StaticWebAssetsFileProvider.Create(WebRoot()), args);
        var checking = args.Contains("--check") || args.Contains("--check-again");
        if (args.Contains("--check"))
        {
            StartupCheck.Forget();
        }

        builder.Services.AddNeuralNetworkLabUI(checking ? StartupCheck.Folder : AppIdentity.DataFolder);
        builder.RootComponents.Add<Routes>("#app");
        if (checking)
        {
            builder.RootComponents.Add<StartupCheck>("body::after");
            StartupCheck.StartWatching(again: args.Contains("--check-again"));
        }

        var app = builder.Build();
        var keeper = app.Services.GetRequiredService<TrainingKeeper>();
        if (!checking) // when checking, only closing the window saves, so it can tell whether that works
        {
            keeper.Start();
        }

        var settings = checking ? new WindowSettings() : WindowSettings.Load();
        StartupCheck.Close = () => app.MainWindow.Close();
        var window = app.MainWindow
            .SetLogVerbosity(0) // it would write every message to the console, several a second
            .SetTitle(AppIdentity.DisplayName)
            .SetUseOsDefaultSize(false)
            .SetUseOsDefaultLocation(settings.Left is null)
            .SetSize(settings.Width, settings.Height);

        var icon = Path.Combine(AppContext.BaseDirectory, OperatingSystem.IsWindows() ? "appicon.ico" : "appicon.png");
        if (File.Exists(icon))
        {
            window.SetIconFile(icon);
        }

        if (settings is { Left: { } left, Top: { } top })
        {
            window.SetLeft(left).SetTop(top);
            window.RegisterWindowCreatedHandler((_, _) => WindowSettings.BringOnScreen(window, settings));
        }

        if (settings.Maximized)
        {
            window.SetMaximized(true);
        }

        window.RegisterWindowClosingHandler((_, _) =>
        {
            if (!checking)
            {
                WindowSettings.Save(window);
            }

            keeper.KeepAll();

            return false; // allow the window to close
        });

        AppDomain.CurrentDomain.UnhandledException += (_, e) =>
            window.ShowMessage($"{AppIdentity.DisplayName} - unexpected error", e.ExceptionObject.ToString());

        app.Run();
    }

    // next to the executable, except in a macOS app bundle, where web assets have to live in Contents/Resources
    private static string WebRoot()
    {
        var beside = Path.Combine(AppContext.BaseDirectory, "wwwroot");
        var bundled = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "Resources", "wwwroot"));
        return !Directory.Exists(beside) && Directory.Exists(bundled) ? bundled : beside;
    }
}
