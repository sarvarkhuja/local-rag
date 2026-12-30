import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Users, FileText, TrendingUp, Settings, Activity, DollarSign } from "lucide-react";
import { AdminLayout } from "@/components/admin/AdminLayout";

const Dashboard = () => {
    const stats = [
        {
            title: "Total Users",
            value: "2,451",
            change: "+12.5%",
            icon: Users,
            description: "Active users this month"
        },
        {
            title: "Tax Forms",
            value: "1,234",
            change: "+8.2%",
            icon: FileText,
            description: "Forms processed this month"
        },
        {
            title: "Revenue",
            value: "$45,231",
            change: "+15.3%",
            icon: DollarSign,
            description: "Total revenue this month"
        },
        {
            title: "System Health",
            value: "99.9%",
            change: "+0.1%",
            icon: Activity,
            description: "Uptime this month"
        }
    ];

    return (
        <AdminLayout>
            <div className="p-6 space-y-6">
                <div>
                    <h1 className="text-3xl font-bold">Dashboard</h1>
                    <p className="text-muted-foreground">
                        Welcome back! Here's an overview of your system.
                    </p>
                </div>

                {/* Stats Grid */}
                <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
                    {stats.map((stat, index) => {
                        const Icon = stat.icon;
                        return (
                            <Card key={index}>
                                <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                                    <CardTitle className="text-sm font-medium">
                                        {stat.title}
                                    </CardTitle>
                                    <Icon className="h-4 w-4 text-muted-foreground" />
                                </CardHeader>
                                <CardContent>
                                    <div className="text-2xl font-bold">{stat.value}</div>
                                    <p className="text-xs text-muted-foreground">
                                        <span className={stat.change.startsWith('+') ? 'text-green-600' : 'text-red-600'}>
                                            {stat.change}
                                        </span>
                                        {' '}from last month
                                    </p>
                                    <p className="text-xs text-muted-foreground mt-1">
                                        {stat.description}
                                    </p>
                                </CardContent>
                            </Card>
                        );
                    })}
                </div>

                {/* Recent Activity */}
                <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-7">
                    <Card className="col-span-4">
                        <CardHeader>
                            <CardTitle>Recent Activity</CardTitle>
                            <CardDescription>
                                Latest system activities and user actions
                            </CardDescription>
                        </CardHeader>
                        <CardContent>
                            <div className="space-y-4">
                                {Array.from({ length: 5 }).map((_, i) => (
                                    <div key={i} className="flex items-center space-x-4">
                                        <div className="w-2 h-2 bg-blue-500 rounded-full" />
                                        <div className="flex-1 space-y-1">
                                            <p className="text-sm font-medium leading-none">
                                                User submitted tax form #{1000 + i}
                                            </p>
                                            <p className="text-xs text-muted-foreground">
                                                {new Date(Date.now() - i * 3600000).toLocaleTimeString()}
                                            </p>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        </CardContent>
                    </Card>

                    <Card className="col-span-3">
                        <CardHeader>
                            <CardTitle>Quick Actions</CardTitle>
                            <CardDescription>
                                Frequently used admin actions
                            </CardDescription>
                        </CardHeader>
                        <CardContent className="space-y-2">
                            <button className="w-full text-left p-2 hover:bg-muted rounded-md transition-colors">
                                <div className="flex items-center space-x-2">
                                    <Users className="h-4 w-4" />
                                    <span className="text-sm">Manage Users</span>
                                </div>
                            </button>
                            <button className="w-full text-left p-2 hover:bg-muted rounded-md transition-colors">
                                <div className="flex items-center space-x-2">
                                    <FileText className="h-4 w-4" />
                                    <span className="text-sm">Review Forms</span>
                                </div>
                            </button>
                            <button className="w-full text-left p-2 hover:bg-muted rounded-md transition-colors">
                                <div className="flex items-center space-x-2">
                                    <TrendingUp className="h-4 w-4" />
                                    <span className="text-sm">View Analytics</span>
                                </div>
                            </button>
                            <button className="w-full text-left p-2 hover:bg-muted rounded-md transition-colors">
                                <div className="flex items-center space-x-2">
                                    <Settings className="h-4 w-4" />
                                    <span className="text-sm">System Settings</span>
                                </div>
                            </button>
                        </CardContent>
                    </Card>
                </div>
            </div>
        </AdminLayout>
    );
};

export default Dashboard; 