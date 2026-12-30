import { useState } from 'react';
import { AdminLayout } from '@/components/admin/AdminLayout';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import {
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
} from '@/components/ui/table';
import {
    DropdownMenu,
    DropdownMenuContent,
    DropdownMenuItem,
    DropdownMenuLabel,
    DropdownMenuSeparator,
    DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogHeader,
    DialogTitle,
    DialogTrigger,
} from '@/components/ui/dialog';
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from '@/components/ui/select';
import {
    MoreHorizontal,
    Search,
    Filter,
    Download,
    Eye,
    CheckCircle,
    XCircle,
    Clock,
    FileText,
    Calendar
} from 'lucide-react';

interface TaxForm {
    id: string;
    formNumber: string;
    formType: string;
    userName: string;
    userEmail: string;
    submissionDate: string;
    status: 'pending' | 'approved' | 'rejected' | 'processing';
    amount: number;
    taxYear: string;
    priority: 'low' | 'medium' | 'high';
}

const Forms = () => {
    const [searchTerm, setSearchTerm] = useState('');
    const [statusFilter, setStatusFilter] = useState<string>('all');
    const [typeFilter, setTypeFilter] = useState<string>('all');
    const [selectedForm, setSelectedForm] = useState<TaxForm | null>(null);
    const [isDetailsDialogOpen, setIsDetailsDialogOpen] = useState(false);

    // Mock data - in real app, this would come from API
    const forms: TaxForm[] = [
        {
            id: '1',
            formNumber: 'TF-2024-001',
            formType: '1040',
            userName: 'John Doe',
            userEmail: 'john@example.com',
            submissionDate: '2024-01-15T10:30:00Z',
            status: 'pending',
            amount: 2500.00,
            taxYear: '2023',
            priority: 'high'
        },
        {
            id: '2',
            formNumber: 'TF-2024-002',
            formType: '1040EZ',
            userName: 'Jane Smith',
            userEmail: 'jane@example.com',
            submissionDate: '2024-01-14T14:20:00Z',
            status: 'approved',
            amount: 1200.00,
            taxYear: '2023',
            priority: 'medium'
        },
        {
            id: '3',
            formNumber: 'TF-2024-003',
            formType: '1065',
            userName: 'Mike Johnson',
            userEmail: 'mike@example.com',
            submissionDate: '2024-01-13T09:15:00Z',
            status: 'processing',
            amount: 8500.00,
            taxYear: '2023',
            priority: 'high'
        },
        {
            id: '4',
            formNumber: 'TF-2024-004',
            formType: '1120',
            userName: 'Sarah Wilson',
            userEmail: 'sarah@example.com',
            submissionDate: '2024-01-12T16:45:00Z',
            status: 'rejected',
            amount: 15000.00,
            taxYear: '2023',
            priority: 'low'
        }
    ];

    const filteredForms = forms.filter(form => {
        const matchesSearch = form.formNumber.toLowerCase().includes(searchTerm.toLowerCase()) ||
            form.userName.toLowerCase().includes(searchTerm.toLowerCase()) ||
            form.userEmail.toLowerCase().includes(searchTerm.toLowerCase());
        const matchesStatus = statusFilter === 'all' || form.status === statusFilter;
        const matchesType = typeFilter === 'all' || form.formType === typeFilter;

        return matchesSearch && matchesStatus && matchesType;
    });

    const getStatusColor = (status: string) => {
        switch (status) {
            case 'approved': return 'bg-green-100 text-green-800';
            case 'rejected': return 'bg-red-100 text-red-800';
            case 'processing': return 'bg-blue-100 text-blue-800';
            case 'pending': return 'bg-yellow-100 text-yellow-800';
            default: return 'bg-gray-100 text-gray-800';
        }
    };

    const getPriorityColor = (priority: string) => {
        switch (priority) {
            case 'high': return 'bg-red-100 text-red-800';
            case 'medium': return 'bg-yellow-100 text-yellow-800';
            case 'low': return 'bg-green-100 text-green-800';
            default: return 'bg-gray-100 text-gray-800';
        }
    };

    const getStatusIcon = (status: string) => {
        switch (status) {
            case 'approved': return <CheckCircle className="h-4 w-4 text-green-600" />;
            case 'rejected': return <XCircle className="h-4 w-4 text-red-600" />;
            case 'processing': return <Clock className="h-4 w-4 text-blue-600" />;
            case 'pending': return <Clock className="h-4 w-4 text-yellow-600" />;
            default: return <Clock className="h-4 w-4 text-gray-600" />;
        }
    };

    const handleViewDetails = (form: TaxForm) => {
        setSelectedForm(form);
        setIsDetailsDialogOpen(true);
    };

    const handleStatusChange = (formId: string, newStatus: string) => {
        // In real app, this would update the database
        console.log(`Updating form ${formId} status to ${newStatus}`);
    };

    return (
        <AdminLayout>
            <div className="p-6 space-y-6">
                {/* Header */}
                <div className="flex justify-between items-center">
                    <div>
                        <h1 className="text-3xl font-bold">Tax Forms</h1>
                        <p className="text-muted-foreground">
                            Review and manage submitted tax forms
                        </p>
                    </div>
                    <Button variant="outline">
                        <Download className="h-4 w-4 mr-2" />
                        Export Forms
                    </Button>
                </div>

                {/* Summary Stats */}
                <div className="grid gap-4 md:grid-cols-4">
                    <Card>
                        <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                            <CardTitle className="text-sm font-medium">Pending Review</CardTitle>
                            <Clock className="h-4 w-4 text-muted-foreground" />
                        </CardHeader>
                        <CardContent>
                            <div className="text-2xl font-bold">
                                {forms.filter(f => f.status === 'pending').length}
                            </div>
                        </CardContent>
                    </Card>
                    <Card>
                        <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                            <CardTitle className="text-sm font-medium">Processing</CardTitle>
                            <FileText className="h-4 w-4 text-muted-foreground" />
                        </CardHeader>
                        <CardContent>
                            <div className="text-2xl font-bold">
                                {forms.filter(f => f.status === 'processing').length}
                            </div>
                        </CardContent>
                    </Card>
                    <Card>
                        <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                            <CardTitle className="text-sm font-medium">Approved</CardTitle>
                            <CheckCircle className="h-4 w-4 text-muted-foreground" />
                        </CardHeader>
                        <CardContent>
                            <div className="text-2xl font-bold">
                                {forms.filter(f => f.status === 'approved').length}
                            </div>
                        </CardContent>
                    </Card>
                    <Card>
                        <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                            <CardTitle className="text-sm font-medium">Total Value</CardTitle>
                            <Calendar className="h-4 w-4 text-muted-foreground" />
                        </CardHeader>
                        <CardContent>
                            <div className="text-2xl font-bold">
                                ${forms.reduce((sum, form) => sum + form.amount, 0).toLocaleString()}
                            </div>
                        </CardContent>
                    </Card>
                </div>

                {/* Filters and Search */}
                <Card>
                    <CardHeader>
                        <CardTitle>Form Management</CardTitle>
                        <CardDescription>
                            Total {filteredForms.length} forms
                        </CardDescription>
                    </CardHeader>
                    <CardContent>
                        <div className="flex flex-col sm:flex-row gap-4 mb-6">
                            <div className="relative flex-1">
                                <Search className="absolute left-3 top-3 h-4 w-4 text-muted-foreground" />
                                <Input
                                    placeholder="Search forms..."
                                    className="pl-10"
                                    value={searchTerm}
                                    onChange={(e) => setSearchTerm(e.target.value)}
                                />
                            </div>
                            <Select value={statusFilter} onValueChange={setStatusFilter}>
                                <SelectTrigger className="w-[180px]">
                                    <Filter className="h-4 w-4 mr-2" />
                                    <SelectValue placeholder="Filter by status" />
                                </SelectTrigger>
                                <SelectContent>
                                    <SelectItem value="all">All Status</SelectItem>
                                    <SelectItem value="pending">Pending</SelectItem>
                                    <SelectItem value="processing">Processing</SelectItem>
                                    <SelectItem value="approved">Approved</SelectItem>
                                    <SelectItem value="rejected">Rejected</SelectItem>
                                </SelectContent>
                            </Select>
                            <Select value={typeFilter} onValueChange={setTypeFilter}>
                                <SelectTrigger className="w-[180px]">
                                    <SelectValue placeholder="Filter by type" />
                                </SelectTrigger>
                                <SelectContent>
                                    <SelectItem value="all">All Types</SelectItem>
                                    <SelectItem value="1040">1040</SelectItem>
                                    <SelectItem value="1040EZ">1040EZ</SelectItem>
                                    <SelectItem value="1065">1065</SelectItem>
                                    <SelectItem value="1120">1120</SelectItem>
                                </SelectContent>
                            </Select>
                        </div>

                        {/* Forms Table */}
                        <div className="border rounded-lg">
                            <Table>
                                <TableHeader>
                                    <TableRow>
                                        <TableHead>Form #</TableHead>
                                        <TableHead>Type</TableHead>
                                        <TableHead>User</TableHead>
                                        <TableHead>Status</TableHead>
                                        <TableHead>Priority</TableHead>
                                        <TableHead>Amount</TableHead>
                                        <TableHead>Submitted</TableHead>
                                        <TableHead className="text-right">Actions</TableHead>
                                    </TableRow>
                                </TableHeader>
                                <TableBody>
                                    {filteredForms.map((form) => (
                                        <TableRow key={form.id}>
                                            <TableCell className="font-medium">
                                                {form.formNumber}
                                            </TableCell>
                                            <TableCell>
                                                <Badge variant="outline">{form.formType}</Badge>
                                            </TableCell>
                                            <TableCell>
                                                <div>
                                                    <div className="font-medium">{form.userName}</div>
                                                    <div className="text-sm text-muted-foreground">{form.userEmail}</div>
                                                </div>
                                            </TableCell>
                                            <TableCell>
                                                <div className="flex items-center space-x-2">
                                                    {getStatusIcon(form.status)}
                                                    <Badge className={getStatusColor(form.status)}>
                                                        {form.status}
                                                    </Badge>
                                                </div>
                                            </TableCell>
                                            <TableCell>
                                                <Badge className={getPriorityColor(form.priority)}>
                                                    {form.priority}
                                                </Badge>
                                            </TableCell>
                                            <TableCell>${form.amount.toLocaleString()}</TableCell>
                                            <TableCell className="text-sm text-muted-foreground">
                                                {new Date(form.submissionDate).toLocaleDateString()}
                                            </TableCell>
                                            <TableCell className="text-right">
                                                <DropdownMenu>
                                                    <DropdownMenuTrigger asChild>
                                                        <Button variant="ghost" className="h-8 w-8 p-0">
                                                            <span className="sr-only">Open menu</span>
                                                            <MoreHorizontal className="h-4 w-4" />
                                                        </Button>
                                                    </DropdownMenuTrigger>
                                                    <DropdownMenuContent align="end">
                                                        <DropdownMenuLabel>Actions</DropdownMenuLabel>
                                                        <DropdownMenuItem onClick={() => handleViewDetails(form)}>
                                                            <Eye className="mr-2 h-4 w-4" />
                                                            View Details
                                                        </DropdownMenuItem>
                                                        <DropdownMenuSeparator />
                                                        <DropdownMenuItem onClick={() => handleStatusChange(form.id, 'approved')}>
                                                            <CheckCircle className="mr-2 h-4 w-4" />
                                                            Approve
                                                        </DropdownMenuItem>
                                                        <DropdownMenuItem onClick={() => handleStatusChange(form.id, 'rejected')}>
                                                            <XCircle className="mr-2 h-4 w-4" />
                                                            Reject
                                                        </DropdownMenuItem>
                                                        <DropdownMenuItem onClick={() => handleStatusChange(form.id, 'processing')}>
                                                            <Clock className="mr-2 h-4 w-4" />
                                                            Set Processing
                                                        </DropdownMenuItem>
                                                    </DropdownMenuContent>
                                                </DropdownMenu>
                                            </TableCell>
                                        </TableRow>
                                    ))}
                                </TableBody>
                            </Table>
                        </div>
                    </CardContent>
                </Card>

                {/* Form Details Dialog */}
                <Dialog open={isDetailsDialogOpen} onOpenChange={setIsDetailsDialogOpen}>
                    <DialogContent className="max-w-2xl">
                        <DialogHeader>
                            <DialogTitle>Form Details</DialogTitle>
                            <DialogDescription>
                                Detailed information about {selectedForm?.formNumber}
                            </DialogDescription>
                        </DialogHeader>
                        {selectedForm && (
                            <div className="space-y-4">
                                <div className="grid grid-cols-2 gap-4">
                                    <div>
                                        <label className="text-sm font-medium">Form Number</label>
                                        <p className="text-sm text-muted-foreground">{selectedForm.formNumber}</p>
                                    </div>
                                    <div>
                                        <label className="text-sm font-medium">Form Type</label>
                                        <p className="text-sm text-muted-foreground">{selectedForm.formType}</p>
                                    </div>
                                    <div>
                                        <label className="text-sm font-medium">User Name</label>
                                        <p className="text-sm text-muted-foreground">{selectedForm.userName}</p>
                                    </div>
                                    <div>
                                        <label className="text-sm font-medium">Email</label>
                                        <p className="text-sm text-muted-foreground">{selectedForm.userEmail}</p>
                                    </div>
                                    <div>
                                        <label className="text-sm font-medium">Tax Year</label>
                                        <p className="text-sm text-muted-foreground">{selectedForm.taxYear}</p>
                                    </div>
                                    <div>
                                        <label className="text-sm font-medium">Amount</label>
                                        <p className="text-sm text-muted-foreground">${selectedForm.amount.toLocaleString()}</p>
                                    </div>
                                    <div>
                                        <label className="text-sm font-medium">Status</label>
                                        <Badge className={getStatusColor(selectedForm.status)}>
                                            {selectedForm.status}
                                        </Badge>
                                    </div>
                                    <div>
                                        <label className="text-sm font-medium">Priority</label>
                                        <Badge className={getPriorityColor(selectedForm.priority)}>
                                            {selectedForm.priority}
                                        </Badge>
                                    </div>
                                </div>
                                <div>
                                    <label className="text-sm font-medium">Submission Date</label>
                                    <p className="text-sm text-muted-foreground">
                                        {new Date(selectedForm.submissionDate).toLocaleString()}
                                    </p>
                                </div>
                                <div className="flex justify-end space-x-2">
                                    <Button variant="outline" onClick={() => setIsDetailsDialogOpen(false)}>
                                        Close
                                    </Button>
                                    <Button variant="outline">
                                        Download Form
                                    </Button>
                                    <Button>
                                        Update Status
                                    </Button>
                                </div>
                            </div>
                        )}
                    </DialogContent>
                </Dialog>
            </div>
        </AdminLayout>
    );
};

export default Forms; 