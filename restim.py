if __name__ == '__main__':
    import sys
    if getattr(sys, 'frozen', False):
        # a packaged app contains only this version
        from qt_ui import mainwindow
        sys.exit(mainwindow.run())
    else:
        import version_switch
        version_switch.main()
