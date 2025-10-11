using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using FellowOakDicom;
using FellowOakDicom.Imaging;
using MedVisionAI.Views;

namespace MedVisionAI;

public partial class App : Application
{
    public override void Initialize()
    {
        new DicomSetupBuilder().RegisterServices(s =>
        {
            s.AddFellowOakDicom();
            s.AddImageManager<SkiaSharpImageManager>(); // 👈 вот ключевая строка
        }).Build();
        AvaloniaXamlLoader.Load(this);
    }

    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            desktop.MainWindow = new MainWindow();
        }
        else if (ApplicationLifetime is ISingleViewApplicationLifetime singleViewPlatform)
        {
            singleViewPlatform.MainView = new MainView();
        }

        base.OnFrameworkInitializationCompleted();
    }
}
