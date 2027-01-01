import Foundation

struct StatsResult: Equatable {
    let totalChunks: Int
    let projects: [String]
    let totalProjects: Int
    let contentTypes: [String]

    init(totalChunks: Int, projects: [String], contentTypes: [String]) {
        self.totalChunks = totalChunks
        self.projects = projects
        self.totalProjects = projects.count
        self.contentTypes = contentTypes
    }

    init(payload: [String: Any]) {
        totalChunks = payload["total_chunks"] as? Int ?? 0
        projects = payload["projects"] as? [String] ?? []
        totalProjects = payload["total_projects"] as? Int ?? projects.count
        contentTypes = payload["content_types"] as? [String] ?? []
    }
}
