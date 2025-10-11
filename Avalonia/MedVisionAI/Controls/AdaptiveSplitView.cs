using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;

namespace MedVisionAI.Controls
{
    public class AdaptiveSplitView : ContentControl
    {
        public static readonly StyledProperty<double> SizePaneProperty = AvaloniaProperty.Register<AdaptiveSplitView, double>(nameof(SizePane), 250);
        public static readonly StyledProperty<double> RealSizePaneProperty = AvaloniaProperty.Register<AdaptiveSplitView, double>(nameof(RealSizePane), 250);
        public static readonly StyledProperty<double> PivotWidthProperty = AvaloniaProperty.Register<AdaptiveSplitView, double>(nameof(PivotWidth), 1000);
        public static readonly StyledProperty<double> ToleranceWidthProperty = AvaloniaProperty.Register<AdaptiveSplitView, double>(nameof(ToleranceWidth), 100);
        public static readonly StyledProperty<Control?> PaneProperty = AvaloniaProperty.Register<AdaptiveSplitView, Control?>(nameof(Pane));
        public static readonly StyledProperty<Control?> HeadContentProperty = AvaloniaProperty.Register<AdaptiveSplitView, Control?>(nameof(HeadContent));

        public double SizePane
        {
            get => GetValue(SizePaneProperty);
            set => SetValue(SizePaneProperty, value);
        }

        public double RealSizePane
        {
            get => GetValue(RealSizePaneProperty);
            private set => SetValue(RealSizePaneProperty, value);
        }

        public double PivotWidth
        {
            get => GetValue(PivotWidthProperty);
            set => SetValue(PivotWidthProperty, value);
        }

        public double ToleranceWidth
        {
            get => GetValue(ToleranceWidthProperty);
            set => SetValue(ToleranceWidthProperty, value);
        }

        public Control? Pane
        {
            get => GetValue(PaneProperty);
            set => SetValue(PaneProperty, value);
        }

        public Control? HeadContent
        {
            get => GetValue(HeadContentProperty);
            set => SetValue(HeadContentProperty, value);
        }

        private SplitView? _splitView;
        private Button? _buttonOpen;
        private Button? _buttonClose;
        private bool _currentState = true;

        protected override void OnApplyTemplate(TemplateAppliedEventArgs e)
        {
            base.OnApplyTemplate(e);

            _splitView = e.NameScope.Find<SplitView>("PART_SplitView");
            _buttonOpen = e.NameScope.Find<Button>("PART_Button_Open");
            _buttonClose = e.NameScope.Find<Button>("PART_Button_Close");

            if (_splitView != null)
            {
                _splitView.DisplayMode = SplitViewDisplayMode.CompactOverlay;
                _splitView.IsPaneOpen = false;

                this.SizeChanged += AdaptiveSplitView_SizeChanged;

                if (_buttonOpen != null)
                {
                    _buttonOpen.Click += (s, e) =>
                    {
                        _splitView.IsPaneOpen = true;
                    };
                }
                if (_buttonClose != null)
                {
                    _buttonClose.Click += (s, e) =>
                    {
                        _splitView.IsPaneOpen = false;
                    };
                }
            }
        }

        private void AdaptiveSplitView_SizeChanged(object? sender, SizeChangedEventArgs e)
        {
            if (_splitView == null) return;
            
            bool newState;

            if (_currentState)
                newState = e.NewSize.Width < (PivotWidth + ToleranceWidth);
            else
                newState = e.NewSize.Width < (PivotWidth - ToleranceWidth);

            if (SizePane <= 0)
                RealSizePane = e.NewSize.Width;
            if (newState)
                RealSizePane = SizePane < e.NewSize.Width ? SizePane : e.NewSize.Width;
            else
                RealSizePane = SizePane;

            if (newState == _currentState) return;

            if (newState)
            {
                _splitView.DisplayMode = SplitViewDisplayMode.CompactOverlay;
                _splitView.IsPaneOpen = false;
                if (_buttonOpen != null) _buttonOpen.IsVisible = true;
                if (_buttonClose != null) _buttonClose.IsVisible = true;
            }
            else
            {
                _splitView.DisplayMode = SplitViewDisplayMode.Inline;
                _splitView.IsPaneOpen = true;
                if(_buttonOpen != null) _buttonOpen.IsVisible = false;
                if(_buttonClose != null) _buttonClose.IsVisible = false;
            }
            _currentState = newState;
        }
    }
}
