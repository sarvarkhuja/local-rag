import { useState } from 'react';
import { AdminLayout } from '@/components/admin/AdminLayout';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Textarea } from '@/components/ui/textarea';
import { Switch } from '@/components/ui/switch';
import { Separator } from '@/components/ui/separator';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from '@/components/ui/select';
import {
    Save,
    Settings as SettingsIcon,
    Mail,
    Shield,
    Database,
    Bell,
    Palette,
    Globe,
    Server,
    Key,
    AlertCircle
} from 'lucide-react';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';

const Settings = () => {
    const [settings, setSettings] = useState({
        // General Settings
        siteName: 'SoliqSmart Tax Guide',
        siteDescription: 'Professional tax optimization and filing platform',
        contactEmail: 'admin@soliqsmart.com',
        supportEmail: 'support@soliqsmart.com',
        maintenanceMode: false,

        // Security Settings
        twoFactorRequired: true,
        sessionTimeout: 30,
        maxLoginAttempts: 5,
        passwordMinLength: 8,

        // Email Settings
        smtpHost: 'smtp.gmail.com',
        smtpPort: 587,
        smtpUsername: '',
        smtpPassword: '',
        fromEmail: 'noreply@soliqsmart.com',

        // Notification Settings
        emailNotifications: true,
        formSubmissionNotifications: true,
        userRegistrationNotifications: true,
        systemAlerts: true,

        // System Settings
        maxFileSize: 10,
        allowedFileTypes: 'pdf,doc,docx,xls,xlsx',
        backupFrequency: 'daily',
        logLevel: 'info',

        // UI Settings
        theme: 'light',
        primaryColor: '#3B82F6',
        logo: '',
    });

    const [isSaving, setIsSaving] = useState(false);

    const handleSave = async () => {
        setIsSaving(true);
        // Simulate API call
        await new Promise(resolve => setTimeout(resolve, 1000));
        setIsSaving(false);
        // Show success message
    };

    const handleSettingChange = (key: string, value: any) => {
        setSettings(prev => ({
            ...prev,
            [key]: value
        }));
    };

    return (
        <AdminLayout>
            <div className="p-6 space-y-6">
                {/* Header */}
                <div className="flex justify-between items-center">
                    <div>
                        <h1 className="text-3xl font-bold">Settings</h1>
                        <p className="text-muted-foreground">
                            Configure system settings and preferences
                        </p>
                    </div>
                    <Button onClick={handleSave} disabled={isSaving}>
                        <Save className="h-4 w-4 mr-2" />
                        {isSaving ? 'Saving...' : 'Save Changes'}
                    </Button>
                </div>

                <Tabs defaultValue="general" className="space-y-4">
                    <TabsList className="grid w-full grid-cols-6">
                        <TabsTrigger value="general">General</TabsTrigger>
                        <TabsTrigger value="security">Security</TabsTrigger>
                        <TabsTrigger value="email">Email</TabsTrigger>
                        <TabsTrigger value="notifications">Notifications</TabsTrigger>
                        <TabsTrigger value="system">System</TabsTrigger>
                        <TabsTrigger value="appearance">Appearance</TabsTrigger>
                    </TabsList>

                    {/* General Settings */}
                    <TabsContent value="general">
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center">
                                    <SettingsIcon className="h-5 w-5 mr-2" />
                                    General Settings
                                </CardTitle>
                                <CardDescription>
                                    Basic application settings and configuration
                                </CardDescription>
                            </CardHeader>
                            <CardContent className="space-y-4">
                                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                    <div className="space-y-2">
                                        <Label htmlFor="siteName">Site Name</Label>
                                        <Input
                                            id="siteName"
                                            value={settings.siteName}
                                            onChange={(e) => handleSettingChange('siteName', e.target.value)}
                                        />
                                    </div>
                                    <div className="space-y-2">
                                        <Label htmlFor="contactEmail">Contact Email</Label>
                                        <Input
                                            id="contactEmail"
                                            type="email"
                                            value={settings.contactEmail}
                                            onChange={(e) => handleSettingChange('contactEmail', e.target.value)}
                                        />
                                    </div>
                                </div>
                                <div className="space-y-2">
                                    <Label htmlFor="siteDescription">Site Description</Label>
                                    <Textarea
                                        id="siteDescription"
                                        value={settings.siteDescription}
                                        onChange={(e) => handleSettingChange('siteDescription', e.target.value)}
                                        rows={3}
                                    />
                                </div>
                                <div className="space-y-2">
                                    <Label htmlFor="supportEmail">Support Email</Label>
                                    <Input
                                        id="supportEmail"
                                        type="email"
                                        value={settings.supportEmail}
                                        onChange={(e) => handleSettingChange('supportEmail', e.target.value)}
                                    />
                                </div>
                                <div className="flex items-center space-x-2">
                                    <Switch
                                        id="maintenanceMode"
                                        checked={settings.maintenanceMode}
                                        onCheckedChange={(checked) => handleSettingChange('maintenanceMode', checked)}
                                    />
                                    <Label htmlFor="maintenanceMode">Maintenance Mode</Label>
                                </div>
                                {settings.maintenanceMode && (
                                    <Alert>
                                        <AlertCircle className="h-4 w-4" />
                                        <AlertTitle>Warning</AlertTitle>
                                        <AlertDescription>
                                            Maintenance mode will disable access for regular users. Only administrators will be able to access the system.
                                        </AlertDescription>
                                    </Alert>
                                )}
                            </CardContent>
                        </Card>
                    </TabsContent>

                    {/* Security Settings */}
                    <TabsContent value="security">
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center">
                                    <Shield className="h-5 w-5 mr-2" />
                                    Security Settings
                                </CardTitle>
                                <CardDescription>
                                    Configure security policies and authentication settings
                                </CardDescription>
                            </CardHeader>
                            <CardContent className="space-y-4">
                                <div className="flex items-center space-x-2">
                                    <Switch
                                        id="twoFactorRequired"
                                        checked={settings.twoFactorRequired}
                                        onCheckedChange={(checked) => handleSettingChange('twoFactorRequired', checked)}
                                    />
                                    <Label htmlFor="twoFactorRequired">Require Two-Factor Authentication</Label>
                                </div>
                                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                    <div className="space-y-2">
                                        <Label htmlFor="sessionTimeout">Session Timeout (minutes)</Label>
                                        <Input
                                            id="sessionTimeout"
                                            type="number"
                                            value={settings.sessionTimeout}
                                            onChange={(e) => handleSettingChange('sessionTimeout', parseInt(e.target.value))}
                                        />
                                    </div>
                                    <div className="space-y-2">
                                        <Label htmlFor="maxLoginAttempts">Max Login Attempts</Label>
                                        <Input
                                            id="maxLoginAttempts"
                                            type="number"
                                            value={settings.maxLoginAttempts}
                                            onChange={(e) => handleSettingChange('maxLoginAttempts', parseInt(e.target.value))}
                                        />
                                    </div>
                                </div>
                                <div className="space-y-2">
                                    <Label htmlFor="passwordMinLength">Minimum Password Length</Label>
                                    <Input
                                        id="passwordMinLength"
                                        type="number"
                                        value={settings.passwordMinLength}
                                        onChange={(e) => handleSettingChange('passwordMinLength', parseInt(e.target.value))}
                                    />
                                </div>
                            </CardContent>
                        </Card>
                    </TabsContent>

                    {/* Email Settings */}
                    <TabsContent value="email">
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center">
                                    <Mail className="h-5 w-5 mr-2" />
                                    Email Settings
                                </CardTitle>
                                <CardDescription>
                                    Configure SMTP settings for sending emails
                                </CardDescription>
                            </CardHeader>
                            <CardContent className="space-y-4">
                                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                    <div className="space-y-2">
                                        <Label htmlFor="smtpHost">SMTP Host</Label>
                                        <Input
                                            id="smtpHost"
                                            value={settings.smtpHost}
                                            onChange={(e) => handleSettingChange('smtpHost', e.target.value)}
                                        />
                                    </div>
                                    <div className="space-y-2">
                                        <Label htmlFor="smtpPort">SMTP Port</Label>
                                        <Input
                                            id="smtpPort"
                                            type="number"
                                            value={settings.smtpPort}
                                            onChange={(e) => handleSettingChange('smtpPort', parseInt(e.target.value))}
                                        />
                                    </div>
                                </div>
                                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                    <div className="space-y-2">
                                        <Label htmlFor="smtpUsername">SMTP Username</Label>
                                        <Input
                                            id="smtpUsername"
                                            value={settings.smtpUsername}
                                            onChange={(e) => handleSettingChange('smtpUsername', e.target.value)}
                                        />
                                    </div>
                                    <div className="space-y-2">
                                        <Label htmlFor="smtpPassword">SMTP Password</Label>
                                        <Input
                                            id="smtpPassword"
                                            type="password"
                                            value={settings.smtpPassword}
                                            onChange={(e) => handleSettingChange('smtpPassword', e.target.value)}
                                        />
                                    </div>
                                </div>
                                <div className="space-y-2">
                                    <Label htmlFor="fromEmail">From Email Address</Label>
                                    <Input
                                        id="fromEmail"
                                        type="email"
                                        value={settings.fromEmail}
                                        onChange={(e) => handleSettingChange('fromEmail', e.target.value)}
                                    />
                                </div>
                                <Button variant="outline">
                                    <Mail className="h-4 w-4 mr-2" />
                                    Test Email Configuration
                                </Button>
                            </CardContent>
                        </Card>
                    </TabsContent>

                    {/* Notification Settings */}
                    <TabsContent value="notifications">
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center">
                                    <Bell className="h-5 w-5 mr-2" />
                                    Notification Settings
                                </CardTitle>
                                <CardDescription>
                                    Configure when and how notifications are sent
                                </CardDescription>
                            </CardHeader>
                            <CardContent className="space-y-4">
                                <div className="space-y-4">
                                    <div className="flex items-center space-x-2">
                                        <Switch
                                            id="emailNotifications"
                                            checked={settings.emailNotifications}
                                            onCheckedChange={(checked) => handleSettingChange('emailNotifications', checked)}
                                        />
                                        <Label htmlFor="emailNotifications">Enable Email Notifications</Label>
                                    </div>
                                    <div className="flex items-center space-x-2">
                                        <Switch
                                            id="formSubmissionNotifications"
                                            checked={settings.formSubmissionNotifications}
                                            onCheckedChange={(checked) => handleSettingChange('formSubmissionNotifications', checked)}
                                        />
                                        <Label htmlFor="formSubmissionNotifications">Form Submission Notifications</Label>
                                    </div>
                                    <div className="flex items-center space-x-2">
                                        <Switch
                                            id="userRegistrationNotifications"
                                            checked={settings.userRegistrationNotifications}
                                            onCheckedChange={(checked) => handleSettingChange('userRegistrationNotifications', checked)}
                                        />
                                        <Label htmlFor="userRegistrationNotifications">User Registration Notifications</Label>
                                    </div>
                                    <div className="flex items-center space-x-2">
                                        <Switch
                                            id="systemAlerts"
                                            checked={settings.systemAlerts}
                                            onCheckedChange={(checked) => handleSettingChange('systemAlerts', checked)}
                                        />
                                        <Label htmlFor="systemAlerts">System Alerts</Label>
                                    </div>
                                </div>
                            </CardContent>
                        </Card>
                    </TabsContent>

                    {/* System Settings */}
                    <TabsContent value="system">
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center">
                                    <Server className="h-5 w-5 mr-2" />
                                    System Settings
                                </CardTitle>
                                <CardDescription>
                                    Configure system performance and storage settings
                                </CardDescription>
                            </CardHeader>
                            <CardContent className="space-y-4">
                                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                    <div className="space-y-2">
                                        <Label htmlFor="maxFileSize">Max File Size (MB)</Label>
                                        <Input
                                            id="maxFileSize"
                                            type="number"
                                            value={settings.maxFileSize}
                                            onChange={(e) => handleSettingChange('maxFileSize', parseInt(e.target.value))}
                                        />
                                    </div>
                                    <div className="space-y-2">
                                        <Label htmlFor="backupFrequency">Backup Frequency</Label>
                                        <Select
                                            value={settings.backupFrequency}
                                            onValueChange={(value) => handleSettingChange('backupFrequency', value)}
                                        >
                                            <SelectTrigger>
                                                <SelectValue />
                                            </SelectTrigger>
                                            <SelectContent>
                                                <SelectItem value="hourly">Hourly</SelectItem>
                                                <SelectItem value="daily">Daily</SelectItem>
                                                <SelectItem value="weekly">Weekly</SelectItem>
                                                <SelectItem value="monthly">Monthly</SelectItem>
                                            </SelectContent>
                                        </Select>
                                    </div>
                                </div>
                                <div className="space-y-2">
                                    <Label htmlFor="allowedFileTypes">Allowed File Types</Label>
                                    <Input
                                        id="allowedFileTypes"
                                        value={settings.allowedFileTypes}
                                        onChange={(e) => handleSettingChange('allowedFileTypes', e.target.value)}
                                        placeholder="pdf,doc,docx,xls,xlsx"
                                    />
                                </div>
                                <div className="space-y-2">
                                    <Label htmlFor="logLevel">Log Level</Label>
                                    <Select
                                        value={settings.logLevel}
                                        onValueChange={(value) => handleSettingChange('logLevel', value)}
                                    >
                                        <SelectTrigger>
                                            <SelectValue />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="error">Error</SelectItem>
                                            <SelectItem value="warn">Warning</SelectItem>
                                            <SelectItem value="info">Info</SelectItem>
                                            <SelectItem value="debug">Debug</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                            </CardContent>
                        </Card>
                    </TabsContent>

                    {/* Appearance Settings */}
                    <TabsContent value="appearance">
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center">
                                    <Palette className="h-5 w-5 mr-2" />
                                    Appearance Settings
                                </CardTitle>
                                <CardDescription>
                                    Customize the look and feel of the application
                                </CardDescription>
                            </CardHeader>
                            <CardContent className="space-y-4">
                                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                    <div className="space-y-2">
                                        <Label htmlFor="theme">Theme</Label>
                                        <Select
                                            value={settings.theme}
                                            onValueChange={(value) => handleSettingChange('theme', value)}
                                        >
                                            <SelectTrigger>
                                                <SelectValue />
                                            </SelectTrigger>
                                            <SelectContent>
                                                <SelectItem value="light">Light</SelectItem>
                                                <SelectItem value="dark">Dark</SelectItem>
                                                <SelectItem value="system">System</SelectItem>
                                            </SelectContent>
                                        </Select>
                                    </div>
                                    <div className="space-y-2">
                                        <Label htmlFor="primaryColor">Primary Color</Label>
                                        <Input
                                            id="primaryColor"
                                            type="color"
                                            value={settings.primaryColor}
                                            onChange={(e) => handleSettingChange('primaryColor', e.target.value)}
                                        />
                                    </div>
                                </div>
                                <div className="space-y-2">
                                    <Label htmlFor="logo">Logo URL</Label>
                                    <Input
                                        id="logo"
                                        value={settings.logo}
                                        onChange={(e) => handleSettingChange('logo', e.target.value)}
                                        placeholder="https://example.com/logo.png"
                                    />
                                </div>
                            </CardContent>
                        </Card>
                    </TabsContent>
                </Tabs>
            </div>
        </AdminLayout>
    );
};

export default Settings; 