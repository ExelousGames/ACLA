import React, { useState } from 'react';
import './login-user.css';
import { useAuth } from "hooks/AuthProvider";
import { useNavigate } from 'react-router-dom';
import { productName } from 'utils/desktop-product';
import {
    Box,
    Button,
    Card,
    Flex,
    Heading,
    Text,
    TextField,
} from "@radix-ui/themes";

const LoginUser = () => {
    const [input, setInput] = useState({
        email: "",
        password: "",
    });
    const [error, setError] = useState('');

    //use Auth custom context
    const auth = useAuth();
    const navigate = useNavigate();

    //when user tries to press login button
    const handleSubmit = (e: React.FormEvent<HTMLFormElement>) => {
        e.preventDefault();
        if (!input.email || !input.password) {
            setError('Please provide email and password.');
            return;
        }
        setError('');
        auth.login(input).catch(() => setError('Login failed. Please try again.'));
    };

    //check changes in the input
    const handleInput = (e: React.ChangeEvent<HTMLInputElement>) => {
        const { name, value } = e.target;
        //if we only called setInput [name]: value, this would remove others from the state. oldValues is the old value of the state
        setInput(oldValues => {
            return { ...oldValues, [name]: value }
        });
    };

    return (
        <form className='center' onSubmit={handleSubmit}>
            <Box width="460px">
                <Card size="4">
                    <Heading as="h3" size="6" trim="start" mb="2">
                        {productName}
                    </Heading>
                    <Text as="p" size="2" color="gray" mb="5">
                        Sign in to record live sessions, train self-driving models, and edit circuit maps.
                    </Text>

                    <Box mb="5">
                        <Flex mb="1">
                            <Text as="label" htmlFor="example-email-field" size="2" weight="bold" >
                                Email address
                            </Text>
                        </Flex>
                        <TextField.Root placeholder="Enter your email" id="example-email-field" name="email" onChange={handleInput} />
                    </Box>

                    <Box mb="5" position="relative">
                        <Flex align="baseline" justify="between" mb="1">
                            <Text as="label" size="2" weight="bold" htmlFor="example-password-field" >
                                Password
                            </Text>
                        </Flex>
                        <TextField.Root placeholder="Enter your password" id="example-password-field" name="password" type="password" onChange={handleInput} />
                    </Box>

                    {error && <Text as="p" role="alert" size="2">{error}</Text>}

                    <Flex mt="6" justify="end" gap="3">
                        <Button
                            variant="outline"
                            onClick={() => navigate('/register')}
                            type="button"
                        >
                            Create an account
                        </Button>
                        <Button type='submit'>Sign in</Button>
                    </Flex>

                </Card>
            </Box>
        </form>
    );
};

export default LoginUser;
