import BrainBarLifecycle
import Darwin
import Foundation

@main
enum BrainBarDaemonMain {
    static func main() {
        BrainBarSignalSafety.ignoreSIGPIPE()
        preparePrivateFolders(home: FileManager.default.homeDirectoryForCurrentUser, dbPath: BrainBarServer.defaultDBPath())
        let uiWatchdog = startUIWatchdog()
        // BRAINBAR_DEBUG_LOG=1 in this process's environment (the LaunchAgent's
        // EnvironmentVariables, or `launchctl setenv` before a kickstart) turns
        // on /tmp/brainbar-debug.log. Without it the server writes only unified
        // logging and the lifecycle log.
        #if DEBUG
        let clock: MCPTransportClock
        do { clock = try MCPTransportClock.processFixture() }
        catch { NSLog("[BrainBarDaemon] Private clock fixture refused"); Foundation.exit(1) }
        #else
        let clock = MCPTransportClock()
        #endif
        let server = BrainBarServer(diagnostics: .daemon(), transportClock: clock)
        server.onStartRejected = { reason in
            NSLog("[BrainBarDaemon] Startup rejected: %@", reason)
            Foundation.exit(1)
        }
        server.onDatabaseReady = { _ in
            NSLog("[BrainBarDaemon] Database ready")
        }
        let termination = BrainBarTerminationSignals {
            server.stop() // Synchronizes cleanup onto the server's request queue.
            uiWatchdog.stop()
        }
        server.start()
        NSLog("[BrainBarDaemon] Started on %@", BrainBarServer.defaultSocketPath())
        withExtendedLifetime(server) {
            withExtendedLifetime(uiWatchdog) {
                withExtendedLifetime(termination) {
                    RunLoop.main.run()
                }
            }
        }
    }

    // Transport health can be the first writer, before the Python drain starts.
    static func preparePrivateFolders(home: URL, dbPath: String, owner: uid_t = geteuid()) {
        guard dbPath == home.appendingPathComponent(".local/share/brainlayer/brainlayer.db").path else { return }
        for root in BrainBarPrivateFolders.Root.allCases {
            do {
                try BrainBarPrivateFolders.withRoot(root, home: home) { fd in
                    var info = stat()
                    guard fstat(fd, &info) == 0 else { throw POSIXError(.init(rawValue: errno) ?? .EIO) }
                    guard info.st_uid == owner, info.st_mode & 0o077 != 0 else { return }
                    if fchmod(fd, info.st_mode & 0o7700) != 0 {
                        throw POSIXError(.init(rawValue: errno) ?? .EIO)
                    }
                }
            } catch {
                NSLog("[BrainBarDaemon] Could not make %@ private: %@", root.rawValue, String(describing: error))
            }
        }
    }

    private static func startUIWatchdog() -> BrainBarLifecycleWatchdog {
        let watchdog = BrainBarLifecycleWatchdog.makeUIWatchdog()
        watchdog.start()
        return watchdog
    }
}
