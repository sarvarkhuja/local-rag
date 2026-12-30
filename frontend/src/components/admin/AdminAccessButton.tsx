import { Link } from 'react-router-dom';
import { Button } from '@/components/ui/button';
import { Shield } from 'lucide-react';

export const AdminAccessButton = () => {
    return (
        <Link to="/admin">
            <Button variant="outline" size="sm" className="gap-2">
                <Shield className="h-4 w-4" />
                Admin Panel
            </Button>
        </Link>
    );
}; 